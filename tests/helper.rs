use std::{
    io::Write,
    process::{Command, Stdio},
};
#[test]
fn empty_requests_and_invalid_command() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sia-perf"))
        .arg("--pipe")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&[0, 0, 255, 0])
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(out.stdout.len(), 96);
    assert!(out
        .stdout
        .as_chunks::<8>()
        .0
        .iter()
        .all(|b| f64::from_le_bytes(*b).is_nan()));
}
