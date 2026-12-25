use bullet_tpu::{
    hlo::{self, ElemTy, FnBuilder, Param, Precision, Ty},
    pjrt::{Api, Arg, Client, CompileOptions},
};

fn plugin() -> Option<String> {
    std::env::var("BULLET_PJRT_PLUGIN").ok()
}

#[test]
fn add_and_matmul() {
    let Some(path) = plugin() else {
        eprintln!("BULLET_PJRT_PLUGIN not set, skipping");
        return;
    };
    let api = Api::load(path).unwrap();
    let client = Client::new(api).unwrap();
    println!("platform {} devices {}", client.platform_name().unwrap(), client.devices().len());

    let ty = Ty::new([2, 2], ElemTy::F32);
    let mut b = FnBuilder::new(Precision::Highest);
    let x = hlo::arg(0, ty.clone());
    let y = hlo::arg(1, ty.clone());
    let s = b.add(&x, &y);
    let x3 = b.reshape(&x, &[1, 2, 2]);
    let y3 = b.reshape(&y, &[1, 2, 2]);
    let m = b.batched_dot(&x3, &y3, 2, 1);
    let m = b.reshape(&m, &[2, 2]);
    let params = [Param { ty: ty.clone(), alias_output: None }, Param { ty: ty.clone(), alias_output: None }];
    let text = hlo::module("smoke", &params, &[s, m], b, 1);
    println!("{text}");

    let exe = client.compile(&text, &CompileOptions { num_replicas: 1, num_outputs: 2 }).unwrap();
    let a = client.buffer_from_host_shaped(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2], 0).unwrap();
    let c = client.buffer_from_host_shaped(&[5.0f32, 6.0, 7.0, 8.0], &[2, 2], 0).unwrap();
    let out = exe.execute(vec![vec![Arg::Borrowed(&a), Arg::Borrowed(&c)]]).unwrap();
    assert_eq!(out[0][0].to_vec::<f32>().unwrap(), vec![6.0, 8.0, 10.0, 12.0]);
    assert_eq!(out[0][1].to_vec::<f32>().unwrap(), vec![19.0, 22.0, 43.0, 50.0]);
}
