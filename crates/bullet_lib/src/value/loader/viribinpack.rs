use std::{
    fs::File,
    io::{BufRead, BufReader, Cursor, Seek, SeekFrom},
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, SyncSender},
    },
};

use crate::game::formats::bulletformat::ChessBoard;

use super::rng::seeded_rng;

use bullet_trainer::reader::DataReader;
use rand::rngs::ThreadRng;
use viriformat::chess::piece::{Colour, PieceType};
pub use viriformat::{
    chess::{board::Board, chessmove::Move},
    dataformat::{Filter, Game, WDL},
};

#[derive(Clone)]
pub enum ViriFilter {
    Builtin(Filter),
    Custom(fn(&Board, Move, i16, f32) -> bool),
}

impl From<Filter> for ViriFilter {
    fn from(value: Filter) -> Self {
        Self::Builtin(value)
    }
}

/// Reads viriformat games, decoding them on `threads` threads, into shuffle buffers of
/// `buffer_size_mb / 2` MB, each handed out whole once shuffled. With more than one thread a
/// buffer is shuffled in parallel, which takes one more buffer of memory (1.5 x `buffer_size_mb`
/// in all, rather than `buffer_size_mb`).
#[derive(Clone)]
pub struct ViriBinpackLoader {
    file_paths: Vec<String>,
    buffer_size: usize,
    threads: usize,
    filter: ViriFilter,
    interleave: bool,
}

impl ViriBinpackLoader {
    pub fn new(path: &str, buffer_size_mb: usize, threads: usize, filter: impl Into<ViriFilter>) -> Self {
        Self::new_concat_multiple(&[path], buffer_size_mb, threads, filter)
    }

    pub fn new_concat_multiple(
        paths: &[&str],
        buffer_size_mb: usize,
        threads: usize,
        filter: impl Into<ViriFilter>,
    ) -> Self {
        Self {
            file_paths: paths.iter().map(|x| x.to_string()).collect(),
            buffer_size: buffer_size_mb * 1024 * 1024 / std::mem::size_of::<ChessBoard>() / 2,
            threads: threads.max(1),
            filter: filter.into(),
            interleave: false,
        }
    }

    pub fn new_interleave_multiple(
        paths: &[&str],
        buffer_size_mb: usize,
        threads: usize,
        filter: impl Into<ViriFilter>,
    ) -> Self {
        Self { interleave: true, ..Self::new_concat_multiple(paths, buffer_size_mb, threads, filter) }
    }
}

impl DataReader<ChessBoard> for ViriBinpackLoader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _: usize, mut f: F) {
        let mut shuffle_buffer = Vec::new();
        shuffle_buffer.reserve_exact(self.buffer_size);

        let file_paths = self.file_paths.clone();
        let buffer_size = self.buffer_size;
        let threads = self.threads;
        let filter = self.filter.clone();
        let interleave = self.interleave;

        let (sender, receiver) = mpsc::sync_channel::<Vec<Vec<u8>>>(4);
        let (msg_sender, msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            if interleave {
                read_interleave(&file_paths, threads, sender, msg_receiver);
            } else {
                read_concat(&file_paths, threads, sender, msg_receiver);
            }
        });

        let (game_sender, game_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(4 * self.threads);
        let (game_msg_sender, game_msg_receiver) = mpsc::sync_channel::<bool>(1);
        // converted positions are copied into the shuffle buffer and their vectors handed back,
        // so that converting does not page fault fresh memory for every position it writes
        let spare = Arc::new(Mutex::new(Vec::<Vec<ChessBoard>>::new()));
        let filler_spare = spare.clone();

        std::thread::spawn(move || {
            'dataloading: while let Ok(games) = receiver.recv() {
                if game_msg_receiver.try_recv().unwrap_or(false) {
                    msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                convert_buffer(threads, &game_sender, &games, &filter, &spare);
            }
        });

        let (buffer_sender, buffer_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(0);
        let (buffer_msg_sender, buffer_msg_receiver) = mpsc::sync_channel::<bool>(1);
        // shuffle buffers handed back by the consumer, so that refilling does not page fault
        // freshly allocated memory (several GB per buffer with large shuffle sizes)
        let (recycle_sender, recycle_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(1);

        std::thread::spawn(move || {
            // receives the shuffled buffer when shuffling in parallel
            let mut scratch = Vec::new();

            'dataloading: while let Ok(game) = game_receiver.recv() {
                if buffer_msg_receiver.try_recv().unwrap_or(false) {
                    game_msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                if shuffle_buffer.len() + game.len() < shuffle_buffer.capacity() {
                    shuffle_buffer.extend_from_slice(&game);
                } else {
                    let diff = shuffle_buffer.capacity() - shuffle_buffer.len();
                    if diff > 0 {
                        shuffle_buffer.extend_from_slice(&game[..diff]);
                    }

                    if threads > 1 {
                        if scratch.capacity() == 0 {
                            scratch.reserve_exact(buffer_size);
                        }
                        shuffle_parallel(&mut shuffle_buffer, &mut scratch, threads, seeded_rng().rand_u64());
                    } else {
                        shuffle(&mut shuffle_buffer);
                    }

                    if buffer_msg_receiver.try_recv().unwrap_or(false) || buffer_sender.send(shuffle_buffer).is_err() {
                        game_msg_sender.send(true).unwrap();
                        break 'dataloading;
                    }

                    shuffle_buffer = match recycle_receiver.try_recv() {
                        Ok(mut buffer) => {
                            buffer.clear();
                            buffer
                        }
                        Err(_) => {
                            let mut buffer = Vec::new();
                            buffer.reserve_exact(buffer_size);
                            buffer
                        }
                    };
                    shuffle_buffer.extend_from_slice(&game[diff..]);
                }

                let mut spare = filler_spare.lock().unwrap();
                if spare.len() < 2 * threads {
                    spare.push(game);
                }
            }
        });

        'dataloading: while let Ok(shuffle_buffer) = buffer_receiver.recv() {
            if f(&shuffle_buffer) {
                buffer_msg_sender.send(true).unwrap();
                break 'dataloading;
            }

            let _ = recycle_sender.try_send(shuffle_buffer);
        }

        drop(buffer_receiver);
    }
}

fn read_concat(file_paths: &[String], threads: usize, sender: SyncSender<Vec<Vec<u8>>>, msg_receiver: Receiver<bool>) {
    let mut games = Vec::new();
    loop {
        let mut count = 0;
        for file_path in file_paths {
            let mut reader = BufReader::new(File::open(file_path).unwrap());

            loop {
                let mut buf = Vec::new();
                if Game::deserialise_fast_into_buffer(&mut reader, &mut buf).is_err() {
                    break;
                }
                count += 1;
                games.push(buf);

                if games.len().is_multiple_of(8192 * threads) {
                    if msg_receiver.try_recv().unwrap_or(false) || sender.send(games).is_err() {
                        return;
                    }
                    games = Vec::new();
                }
            }
        }
        if count == 0 {
            return;
        }
    }
}

fn read_interleave(
    file_paths: &[String],
    threads: usize,
    sender: SyncSender<Vec<Vec<u8>>>,
    msg_receiver: Receiver<bool>,
) {
    const GAMES_READ_PER_FILE: u64 = 16;

    let counts: Vec<u64> = file_paths
        .iter()
        .map(|path| {
            let mut reader = BufReader::new(File::open(path).unwrap());
            let mut count = 0;
            let mut buf = Vec::new();
            while !reader.fill_buf().unwrap().is_empty() {
                buf.clear();
                Game::deserialise_fast_into_buffer(&mut reader, &mut buf).unwrap();
                count += 1;
            }
            count
        })
        .collect();
    let total = counts.iter().sum::<u64>();
    if total == 0 {
        return;
    }

    let mut games = Vec::new();
    let mut rng = seeded_rng();

    'dataloading: loop {
        let mut streams: Vec<_> = counts.iter().map(|&count| (count, 0)).collect();
        let mut remaining = total;

        while remaining > 0 {
            let mut spot = rng.rand_range(0..remaining);
            let mut idx = 0;
            while streams[idx].0 <= spot {
                spot -= streams[idx].0;
                idx += 1;
            }

            let (games_left, offset) = &mut streams[idx];
            let mut reader = BufReader::new(File::open(&file_paths[idx]).unwrap());
            reader.seek(SeekFrom::Start(*offset)).unwrap();

            for _ in 0..GAMES_READ_PER_FILE.min(*games_left) {
                let mut buf = Vec::new();
                Game::deserialise_fast_into_buffer(&mut reader, &mut buf).unwrap();
                *offset += buf.len() as u64;
                *games_left -= 1;
                remaining -= 1;
                games.push(buf);

                if games.len().is_multiple_of(8192 * threads) {
                    if msg_receiver.try_recv().unwrap_or(false) || sender.send(games).is_err() {
                        break 'dataloading;
                    }

                    games = Vec::new();
                }
            }
        }
    }
}

fn convert_buffer(
    threads: usize,
    sender: &SyncSender<Vec<ChessBoard>>,
    games: &[Vec<u8>],
    filter: &ViriFilter,
    spare: &Mutex<Vec<Vec<ChessBoard>>>,
) {
    let chunk_size = games.len().div_ceil(threads);

    std::thread::scope(|s| {
        for chunk in games.chunks(chunk_size) {
            let this_sender = sender.clone();
            s.spawn(move || {
                // every move record is 4 bytes, so this bounds the positions and the buffer
                // never reallocates
                let mut buffer = spare.lock().unwrap().pop().unwrap_or_default();
                buffer.clear();
                buffer.reserve(chunk.iter().map(|g| g.len() / 4).sum());

                let mut reusable = Vec::new();
                for game_bytes in chunk {
                    let game = Game::deserialise_from(&mut Cursor::new(game_bytes), reusable).unwrap();
                    parse_into_buffer(&game, &mut buffer, filter);
                    reusable = game.moves;
                }

                this_sender.send(buffer)
            });
        }
    });
}

/// Positions of `game` that pass `filter`, appended to `buffer`.
///
/// Produces exactly what viriformat's `Game::splat_to_bulletformat(_with_filter_callback)`
/// produces, but converts boards without allocating:
/// `bulletformat::ChessBoard::from_raw` builds an error `String` for every piece it looks up,
/// which made the allocator the largest cost of reading.
fn parse_into_buffer(game: &Game, buffer: &mut Vec<ChessBoard>, filter: &ViriFilter) {
    match filter {
        ViriFilter::Builtin(filter) => {
            splat(game, buffer, |mv, eval, board, outcome, rng| filter.should_filter(mv, eval, board, outcome, rng))
        }
        ViriFilter::Custom(filter) => splat(game, buffer, |mv, eval, board, wdl, _| {
            !filter(
                board,
                mv,
                eval as i16,
                match wdl {
                    WDL::Win => 1.0,
                    WDL::Draw => 0.5,
                    WDL::Loss => 0.0,
                },
            )
        }),
    }
}

/// `Game::splat_to_bulletformat_with_filter_callback`, converting with [`to_bulletformat`].
fn splat(
    game: &Game,
    buffer: &mut Vec<ChessBoard>,
    mut should_filter: impl FnMut(Move, i32, &Board, WDL, &mut ThreadRng) -> bool,
) {
    let mut rng = rand::rng();
    let (mut board, _, wdl, _) = game.initial_position.unpack();
    let outcome = WDL::from_packed(wdl);

    for (mv, eval) in &game.moves {
        let eval = eval.get();
        if !should_filter(*mv, i32::from(eval), &board, outcome, &mut rng) {
            buffer.push(to_bulletformat(&board, wdl, eval));
        }
        board.make_move_simple(*mv);
    }
}

/// `Board::to_bulletformat` (that is, `bulletformat::ChessBoard::from_raw`) without allocating.
/// Panics where that returns an error (a square with a colour but no piece).
fn to_bulletformat(board: &Board, wdl: u8, eval: i16) -> ChessBoard {
    let layout = &board.pieces;
    let mut bbs = [
        layout.occupied_co(Colour::White).inner(),
        layout.occupied_co(Colour::Black).inner(),
        layout.of_type(PieceType::Pawn).inner(),
        layout.of_type(PieceType::Knight).inner(),
        layout.of_type(PieceType::Bishop).inner(),
        layout.of_type(PieceType::Rook).inner(),
        layout.of_type(PieceType::Queen).inner(),
        layout.of_type(PieceType::King).inner(),
    ];
    let mut score = eval;
    let mut result = f32::from(wdl) / 2.0;

    if board.turn() != Colour::White {
        for bb in bbs.iter_mut() {
            *bb = bb.swap_bytes();
        }
        bbs.swap(0, 1);
        score = -score;
        result = 1.0 - result;
    }

    let occ = bbs[0] | bbs[1];
    let mut pcs = [0u8; 16];
    let mut idx = 0;
    let mut occ2 = occ;
    while occ2 > 0 {
        let sq = occ2.trailing_zeros();
        let bit = 1u64 << sq;
        occ2 &= occ2 - 1;

        let colour = u8::from((bit & bbs[1]) > 0) << 3;
        let piece = bbs.iter().skip(2).position(|bb| bit & bb > 0).expect("No Piece Found!");
        let pc = colour | piece as u8;
        pcs[idx / 2] |= pc << (4 * (idx & 1));
        idx += 1;
    }

    ChessBoard {
        occ,
        pcs,
        score,
        result: (2.0 * result) as u8,
        ksq: (bbs[0] & bbs[7]).trailing_zeros() as u8,
        opp_ksq: (bbs[1] & bbs[7]).trailing_zeros() as u8 ^ 56,
        extra: [0; 3],
    }
}

fn shuffle(data: &mut [ChessBoard]) {
    shuffle_with(data, &mut seeded_rng());
}

/// Fisher-Yates shuffle.
fn shuffle_with(data: &mut [ChessBoard], rng: &mut oorandom::Rand64) {
    for i in (0..data.len()).rev() {
        let idx = rng.rand_range(0..i as u64 + 1) as usize;
        data.swap(idx, i);
    }
}

/// Uniformly random permutation of `data` with `threads` threads (Rao-Sandelius): each element
/// is dealt to one of `threads` piles at random, each pile is Fisher-Yates shuffled, and the piles
/// are concatenated. On return `data` holds the result and `scratch` the old buffer (its contents
/// are unspecified; its capacity must be at least `data.len()`, and it is swapped with `data`, so
/// both keep their capacities).
///
/// A single thread shuffling a buffer of several GB waits on a cache and TLB miss for nearly every
/// swap (about 50 ns each), which capped reading at about 20 M positions/s and stalled reading
/// while it ran.
fn shuffle_parallel(data: &mut Vec<ChessBoard>, scratch: &mut Vec<ChessBoard>, threads: usize, seed: u64) {
    struct Out(*mut ChessBoard);
    // SAFETY: threads write disjoint ranges (see below)
    unsafe impl Sync for Out {}

    let n = data.len();
    let piles = threads.clamp(1, 256);
    assert!(scratch.capacity() >= n, "Shuffle scratch buffer is too small");

    let rng = |t: usize, round: u128| oorandom::Rand64::new((u128::from(seed) << 64) | (round << 32) | t as u128);

    // deal: the pile of every element, and per part (contiguous, one per thread) pile counts
    let part = n.div_ceil(threads).max(1);
    let mut pile_of = vec![0u8; n];
    let counts = std::thread::scope(|s| {
        let handles = pile_of
            .chunks_mut(part)
            .enumerate()
            .map(|(t, out)| {
                s.spawn(move || {
                    let mut rng = rng(t, 0);
                    let mut counts = vec![0usize; piles];
                    for p in out.iter_mut() {
                        *p = rng.rand_range(0..piles as u64) as u8;
                        counts[usize::from(*p)] += 1;
                    }
                    counts
                })
            })
            .collect::<Vec<_>>();
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    });

    // where each part's elements of each pile go: piles in order, and parts in order within a pile
    let mut starts = vec![vec![0usize; piles]; counts.len()];
    let mut pile_starts = vec![0usize; piles + 1];
    let mut offset = 0;
    for p in 0..piles {
        pile_starts[p] = offset;
        for (t, counts) in counts.iter().enumerate() {
            starts[t][p] = offset;
            offset += counts[p];
        }
    }
    pile_starts[piles] = offset;
    assert_eq!(offset, n);

    // scatter into the scratch buffer
    let out = Out(scratch.as_mut_ptr());
    std::thread::scope(|s| {
        for ((data, piles), mut next) in data.chunks(part).zip(pile_of.chunks(part)).zip(starts) {
            let out = &out;
            s.spawn(move || {
                for (x, &p) in data.iter().zip(piles) {
                    // SAFETY: the ranges `starts[t][p]..starts[t][p] + counts[t][p]` partition
                    // `0..n`, each is written only by thread `t`, and `n <= capacity`
                    unsafe { out.0.add(next[usize::from(p)]).write(*x) };
                    next[usize::from(p)] += 1;
                }
            });
        }
    });
    // SAFETY: every element of `0..n` was written above
    unsafe { scratch.set_len(n) };
    drop(pile_of);

    // shuffle each pile
    std::thread::scope(|s| {
        let mut rest = scratch.as_mut_slice();
        for p in 0..piles {
            let (pile, tail) = rest.split_at_mut(pile_starts[p + 1] - pile_starts[p]);
            rest = tail;
            s.spawn(move || shuffle_with(pile, &mut rng(p, 1)));
        }
    });

    std::mem::swap(data, scratch);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Boards along pseudo-random legal playouts: both sides to move, every result.
    #[test]
    fn conversion_matches_viriformat() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut checked = 0;
        for _ in 0..40 {
            let mut board = Board::default();
            for _ in 0..200 {
                for wdl in 0..3 {
                    let eval = (rand() % 4001) as i16 - 2000;
                    let expected = board.to_bulletformat(wdl, eval).unwrap();
                    assert_eq!(to_bulletformat(&board, wdl, eval), expected);
                    checked += 1;
                }
                let moves = board.legal_moves();
                if moves.is_empty() {
                    break;
                }
                board.make_move_simple(moves[(rand() % moves.len() as u64) as usize]);
            }
        }
        assert!(checked > 10_000);
    }

    #[test]
    fn parallel_shuffle_is_a_uniform_permutation() {
        let make = |n: usize| (0..n).map(|i| ChessBoard { occ: i as u64, ..Default::default() }).collect::<Vec<_>>();

        // a permutation, for awkward sizes and thread counts
        for (n, threads) in [(0, 3), (1, 4), (5, 8), (1000, 3), (4099, 7), (100_000, 16)] {
            let mut data = make(n);
            let mut scratch = Vec::with_capacity(n);
            shuffle_parallel(&mut data, &mut scratch, threads, n as u64 * 31 + 1);
            let mut seen = data.iter().map(|x| x.occ).collect::<Vec<_>>();
            seen.sort_unstable();
            assert!(seen.iter().copied().eq(0..n as u64), "n = {n}, threads = {threads}");
        }

        // every element equally likely in every slot: chi-squared over slot x element counts
        let (n, trials) = (6usize, 12_000u64);
        let mut counts = vec![0u64; n * n];
        let mut data = make(n);
        let mut scratch = Vec::with_capacity(n);
        for seed in 0..trials {
            shuffle_parallel(&mut data, &mut scratch, 4, seed);
            for (slot, x) in data.iter().enumerate() {
                counts[slot * n + x.occ as usize] += 1;
            }
        }
        let expected = trials as f64 / n as f64;
        let chi2 = counts.iter().map(|&c| (c as f64 - expected).powi(2) / expected).sum::<f64>();
        // 25 degrees of freedom: p = 0.001 at 52.6
        assert!(chi2 < 52.6, "chi-squared {chi2}");
    }
}
