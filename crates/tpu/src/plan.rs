//! Device encodings of sparse inputs.
//!
//! Hot/cold: the most frequent `n` features of a sparse input ("hot") are handled on the device
//! as a dense one-hot matrix multiplied on the matrix units; the remaining ("cold") active
//! features are sent as a flat list of `(position, feature)` pairs and handled with
//! gather/scatter.
//!
//! Blocks: when every position's active features lie in a single block of `size` consecutive
//! features (e.g. king-bucketed inputs), positions are grouped by block and each group is
//! multiplied with its own `size`-row slice of the weights: no hot/cold split and no scatter.
//!
//! Every active feature is encoded: if a batch needs more room than the current capacities,
//! the plan grows ([`SparsePlan::grow`]) and the step is recompiled.

/// Hot set and capacities for one sparse input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparsePlan {
    /// Number of input features (columns of the weight matrix).
    pub vocab: usize,
    /// Slots per position in bullet's raw buffers.
    pub nnz: usize,
    /// Hot feature ids, by hot index (length is a multiple of 128).
    pub hot_ids: Vec<i32>,
    /// Hot index of each feature, or -1.
    pub rank: Vec<i32>,
    /// Hot slots per position.
    pub k_hot: usize,
    /// Cold `(position, feature)` pairs per device.
    pub cold_cap: usize,
    /// Block encoding instead of hot/cold (then `hot_ids`, `rank` and `cold_cap` are unused).
    pub blocks: Option<Blocks>,
}

/// Block layout of a sparse input whose positions each use features of a single block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blocks {
    /// Features per block (a multiple of 128 dividing the vocabulary).
    pub size: usize,
    /// Rows reserved for the positions of each block, per device.
    pub caps: Vec<usize>,
}

/// Device-ready encoding of one shard of a sparse input.
///
/// For block plans the three vectors hold instead: `hot` the `[rows, nnz]` block-local feature
/// indices of the positions grouped by block (padded with the block size), `cold_pos` the
/// position of each grouped row (`[rows]`, padded with 0) and `cold_id` the grouped row of each
/// position (`[positions]`).
pub struct Encoded {
    /// `[positions, k_hot]` hot indices, padded with `n`.
    pub hot: Vec<i32>,
    /// `[cold_cap]` positions of cold features, padded with `positions`. Ascending: the device
    /// program relies on it (sorted scatter).
    pub cold_pos: Vec<i32>,
    /// `[cold_cap]` cold feature ids, padded with `vocab`.
    pub cold_id: Vec<i32>,
}

/// Rows read ahead while encoding: rows are a few cache lines at a stride of `nnz` values (about
/// 1 KB for 248 slots), which the hardware prefetchers do not follow, so without this every row
/// waits on main memory.
const PREFETCH_ROWS: usize = 8;

/// Prefetch the first two cache lines of the row starting at `start`, if any.
#[inline(always)]
fn prefetch_row(raw: &[i32], start: usize) {
    #[cfg(target_arch = "x86_64")]
    if start < raw.len() {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: prefetching has no observable effect, and the addresses are within `raw` or
        // at most one cache line past the start of its last row
        unsafe {
            let ptr = raw.as_ptr().add(start).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(ptr);
            _mm_prefetch::<_MM_HINT_T0>(ptr.wrapping_add(64));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (raw, start);
}

fn round_up(x: usize, m: usize) -> usize {
    x.div_ceil(m).max(1) * m
}

/// Active features of each row, following bullet's semantics (a row ends at its first index
/// outside `0..vocab`).
fn active(row: &[i32], vocab: usize) -> impl Iterator<Item = usize> + '_ {
    row.iter().map_while(move |&i| (i >= 0 && (i as usize) < vocab).then_some(i as usize))
}

impl SparsePlan {
    /// Pick the `n` most frequent features (`n` rounded down to a multiple of 128).
    pub fn from_frequencies(freq: &[u64], nnz: usize, n: usize) -> Self {
        let vocab = freq.len();
        let n = (n.min(round_up(vocab, 128)) / 128).max(1) * 128;
        let mut order = (0..vocab).collect::<Vec<_>>();
        order.sort_by_key(|&i| (std::cmp::Reverse(freq[i]), i));
        let mut rank = vec![-1; vocab];
        let mut hot_ids = Vec::with_capacity(n);
        for (r, &f) in order.iter().take(n).enumerate() {
            rank[f] = r as i32;
            hot_ids.push(f as i32);
        }
        // pad the hot set if the vocabulary is smaller than n: padded ids are never referenced
        // by hot indices, any valid row id works
        while hot_ids.len() < n {
            hot_ids.push(0);
        }
        Self { vocab, nnz, hot_ids, rank, k_hot: 8, cold_cap: 1024, blocks: None }
    }

    /// A block plan (see [`Self::detect_blocks`]) with empty capacities.
    pub fn blocked(vocab: usize, nnz: usize, size: usize) -> Self {
        assert!(size.is_multiple_of(128) && vocab.is_multiple_of(size));
        let blocks = Blocks { size, caps: vec![0; vocab / size] };
        Self { vocab, nnz, hot_ids: Vec::new(), rank: Vec::new(), k_hot: nnz, cold_cap: 0, blocks: Some(blocks) }
    }

    /// The smallest block size (a multiple of 128 dividing `vocab`, with at least two blocks)
    /// such that every position of `raw` has all its active features in one block.
    pub fn detect_blocks(raw: &[i32], nnz: usize, vocab: usize) -> Option<usize> {
        (1..)
            .map(|k| k * 128)
            .take_while(|&size| size * 2 <= vocab)
            .filter(|&size| vocab.is_multiple_of(size))
            .find(|&size| raw.chunks_exact(nnz).all(|row| block_of(row, vocab, size).is_some()))
    }

    /// Number of `i32` values of each of the three device arguments for `positions` positions.
    pub fn param_lens(&self, positions: usize) -> [usize; 3] {
        match &self.blocks {
            Some(b) => {
                let rows = b.caps.iter().sum::<usize>();
                [rows * self.nnz, rows, positions]
            }
            None => [positions * self.k_hot, self.cold_cap, self.cold_cap],
        }
    }

    /// Shape of the first device argument (hot indices, or block-local indices).
    pub fn first_dims(&self, positions: usize) -> [usize; 2] {
        match &self.blocks {
            Some(b) => [b.caps.iter().sum(), self.nnz],
            None => [positions, self.k_hot],
        }
    }

    /// Capacity requirements of a raw shard, combined over shards with [`combine`] and applied
    /// with [`Self::grow`]: (max hot features in a position, cold features) for hot/cold plans,
    /// positions per block for block plans. `None` if a position spans several blocks (the plan
    /// cannot encode the shard and must be replaced).
    pub fn requirements(&self, raw: &[i32]) -> Option<Vec<usize>> {
        match &self.blocks {
            Some(b) => {
                let mut counts = vec![0; b.caps.len()];
                for row in raw.chunks_exact(self.nnz) {
                    counts[block_of(row, self.vocab, b.size)?] += 1;
                }
                Some(counts)
            }
            None => {
                let (h, c) = self.needs(raw);
                Some(vec![h, c])
            }
        }
    }

    /// Grow the capacities (with headroom) to fit the given requirements. Returns true if they
    /// changed.
    pub fn grow(&mut self, req: &[usize]) -> bool {
        match &mut self.blocks {
            Some(b) => {
                let mut changed = false;
                for (cap, &n) in b.caps.iter_mut().zip(req) {
                    if n > *cap {
                        *cap = round_up(n + n / 4 + 32, 128);
                        changed = true;
                    }
                }
                changed
            }
            None => self.fit(req[0], req[1]),
        }
    }

    /// Short description of the capacities, for logs.
    pub fn describe(&self) -> String {
        match &self.blocks {
            Some(b) => format!(
                "{} blocks of {} features, {} rows ({:?})",
                b.caps.len(),
                b.size,
                b.caps.iter().sum::<usize>(),
                b.caps
            ),
            None => format!("{} hot slots, {} cold entries", self.k_hot, self.cold_cap),
        }
    }

    pub fn n(&self) -> usize {
        self.hot_ids.len()
    }

    /// Feature frequencies of a raw `[positions, nnz]` buffer, added to `freq`.
    pub fn count(raw: &[i32], nnz: usize, freq: &mut [u64]) {
        for row in raw.chunks_exact(nnz) {
            for f in active(row, freq.len()) {
                freq[f] += 1;
            }
        }
    }

    /// (max hot features in a position, number of cold features) of a raw shard.
    pub fn needs(&self, raw: &[i32]) -> (usize, usize) {
        let mut max_hot = 0;
        let mut cold = 0;
        for row in raw.chunks_exact(self.nnz) {
            let mut hot = 0;
            for f in active(row, self.vocab) {
                if self.rank[f] >= 0 {
                    hot += 1;
                } else {
                    cold += 1;
                }
            }
            max_hot = max_hot.max(hot);
        }
        (max_hot, cold)
    }

    /// Grow the capacities (with headroom) so that a shard with the given needs fits.
    /// Returns true if they changed.
    pub fn fit(&mut self, max_hot: usize, cold: usize) -> bool {
        let mut changed = false;
        if max_hot > self.k_hot {
            self.k_hot = round_up(max_hot + max_hot / 8, 8);
            changed = true;
        }
        if cold > self.cold_cap {
            self.cold_cap = round_up(cold + cold / 4, 1024);
            changed = true;
        }
        changed
    }

    /// Encode a raw `[positions, nnz]` shard. Panics if it does not fit the capacities.
    pub fn encode(&self, raw: &[i32]) -> Encoded {
        self.try_encode(raw).expect("sparse plan capacity exceeded")
    }

    /// Encode a raw `[positions, nnz]` shard, or `None` if it does not fit the capacities.
    pub fn try_encode(&self, raw: &[i32]) -> Option<Encoded> {
        let mut out = Encoded { hot: Vec::new(), cold_pos: Vec::new(), cold_id: Vec::new() };
        self.try_encode_into(raw, &mut out).then_some(out)
    }

    /// [`Self::try_encode`] into the vectors of `out` (whatever they held), so that encoding
    /// batch after batch reuses memory instead of page faulting fresh allocations of several MB.
    /// Returns false (leaving `out` unspecified) if the shard does not fit the capacities.
    pub fn try_encode_into(&self, raw: &[i32], out: &mut Encoded) -> bool {
        if let Some(blocks) = &self.blocks {
            return self.encode_blocks(blocks, raw, out);
        }
        let positions = raw.len() / self.nnz;
        let n = self.n() as i32;
        let reset = |v: &mut Vec<i32>, len: usize, value: i32| {
            v.clear();
            v.resize(len, value);
        };
        reset(&mut out.hot, positions * self.k_hot, n);
        reset(&mut out.cold_pos, self.cold_cap, positions as i32);
        reset(&mut out.cold_id, self.cold_cap, self.vocab as i32);
        let Encoded { hot, cold_pos, cold_id } = out;
        let mut c = 0;

        for (p, row) in raw.chunks_exact(self.nnz).enumerate() {
            prefetch_row(raw, (p + PREFETCH_ROWS) * self.nnz);
            let mut h = 0;
            for f in active(row, self.vocab) {
                let r = self.rank[f];
                if r >= 0 {
                    if h == self.k_hot {
                        return false;
                    }
                    hot[p * self.k_hot + h] = r;
                    h += 1;
                } else {
                    if c == self.cold_cap {
                        return false;
                    }
                    cold_pos[c] = p as i32;
                    cold_id[c] = f as i32;
                    c += 1;
                }
            }
        }

        true
    }
}

impl SparsePlan {
    fn encode_blocks(&self, blocks: &Blocks, raw: &[i32], out: &mut Encoded) -> bool {
        let (size, nnz) = (blocks.size, self.nnz);
        let positions = raw.len() / nnz;
        let rows = blocks.caps.iter().sum::<usize>();
        let mut next = Vec::with_capacity(blocks.caps.len());
        let mut start = 0;
        for &c in &blocks.caps {
            next.push(start);
            start += c;
        }
        let ends = next.iter().zip(&blocks.caps).map(|(s, c)| s + c).collect::<Vec<_>>();

        let reset = |v: &mut Vec<i32>, len: usize, value: i32| {
            v.clear();
            v.resize(len, value);
        };
        reset(&mut out.hot, rows * nnz, size as i32);
        reset(&mut out.cold_pos, rows, 0);
        reset(&mut out.cold_id, positions, 0);
        let Encoded { hot: local, cold_pos: perm, cold_id: inv } = out;

        for (p, row) in raw.chunks_exact(nnz).enumerate() {
            let Some(g) = block_of(row, self.vocab, size) else { return false };
            let r = next[g];
            if r == ends[g] {
                return false;
            }
            next[g] += 1;
            perm[r] = p as i32;
            inv[p] = r as i32;
            for (k, f) in active(row, self.vocab).enumerate() {
                local[r * nnz + k] = (f - g * size) as i32;
            }
        }
        true
    }
}

/// The block of `size` features holding all active features of `row` (block 0 if it has none),
/// or `None` if they span several blocks.
fn block_of(row: &[i32], vocab: usize, size: usize) -> Option<usize> {
    let mut it = active(row, vocab);
    let Some(first) = it.next() else { return Some(0) };
    let g = first / size;
    it.all(|f| f / size == g).then_some(g)
}

/// Element-wise maximum of two shards' requirements (`None` if either cannot be encoded).
pub fn combine(a: Option<Vec<usize>>, b: Option<Vec<usize>>) -> Option<Vec<usize>> {
    let (a, b) = (a?, b?);
    Some(a.iter().zip(&b).map(|(x, y)| *x.max(y)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_roundtrip() {
        // vocab 300, two features much more frequent
        let mut freq = vec![1u64; 300];
        freq[7] = 100;
        freq[250] = 50;
        let mut plan = SparsePlan::from_frequencies(&freq, 4, 128);
        assert_eq!(plan.n(), 128);
        assert_eq!(plan.hot_ids[0], 7);
        assert_eq!(plan.hot_ids[1], 250);

        // second row has garbage after its terminator
        let raw = [7, 299, 250, -1, 3, -1, 299, 299];
        let (h, c) = plan.needs(&raw);
        assert_eq!((h, c), (2, 1)); // 299 is cold (rank >= 128 by id order), 3 is hot
        plan.fit(h, c);
        let small = SparsePlan { k_hot: 1, ..plan.clone() };
        assert!(small.try_encode(&raw).is_none());
        let e = plan.encode(&raw);
        let k = plan.k_hot;
        assert_eq!(&e.hot[..3], &[0, 1, 128]);
        assert_eq!(e.hot[k], plan.rank[3]);
        assert_eq!(e.cold_pos[0], 0);
        assert_eq!(e.cold_id[0], 299);
        assert_eq!(e.cold_pos[1], 2);
        assert_eq!(e.cold_id[1], 300);

        // encoding into used vectors gives the same result
        let mut reused = Encoded { hot: vec![-5; 3], cold_pos: vec![9; 5000], cold_id: vec![] };
        assert!(plan.try_encode_into(&raw, &mut reused));
        assert_eq!((&reused.hot, &reused.cold_pos, &reused.cold_id), (&e.hot, &e.cold_pos, &e.cold_id));
        assert!(!small.try_encode_into(&raw, &mut reused));
    }

    #[test]
    fn blocks_roundtrip() {
        // vocab 512 in blocks of 128 (with 256 the first two rows would also share a block)
        let nnz = 3;
        let raw = [5, 7, -1, 300, 260, 299, -1, 9, 9, 131, 1000, 3];
        assert_eq!(SparsePlan::detect_blocks(&raw, nnz, 512), Some(128));
        assert_eq!(SparsePlan::detect_blocks(&[5, 200, -1], nnz, 512), Some(256));
        assert_eq!(SparsePlan::detect_blocks(&[5, 300, -1], nnz, 512), None);

        let mut plan = SparsePlan::blocked(512, nnz, 128);
        assert!(plan.try_encode(&raw).is_none());
        let req = plan.requirements(&raw).unwrap();
        // rows: block 0, block 2, block 0 (empty), block 1 (terminated by 1000 >= vocab)
        assert_eq!(req, vec![2, 1, 1, 0]);
        assert!(plan.grow(&req));
        let caps = plan.blocks.as_ref().unwrap().caps.clone();
        assert_eq!(caps, vec![128, 128, 128, 0]);
        let e = plan.encode(&raw);
        assert_eq!(plan.param_lens(4), [384 * nnz, 384, 4]);
        assert_eq!(e.hot.len(), 384 * nnz);
        // block 0 rows 0, 1: positions 0 and 2; block 1 row 128: position 3; block 2 row 256: position 1
        assert_eq!(&e.cold_id, &[0, 256, 1, 128]);
        assert_eq!((e.cold_pos[0], e.cold_pos[1], e.cold_pos[128], e.cold_pos[256]), (0, 2, 3, 1));
        assert_eq!(&e.hot[..3], &[5, 7, 128]);
        assert_eq!(&e.hot[3..6], &[128, 128, 128]);
        assert_eq!(&e.hot[128 * nnz..128 * nnz + 3], &[3, 128, 128]);
        assert_eq!(&e.hot[256 * nnz..256 * nnz + 3], &[44, 4, 43]);
        assert!(plan.requirements(&[5, 300, -1]).is_none());
    }
}
