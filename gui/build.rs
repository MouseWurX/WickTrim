fn main() {
    println!("cargo:rerun-if-changed=icon/wicktrim.ico");
    #[cfg(windows)]
    winresource::WindowsResource::new().set_icon("icon/wicktrim.ico").compile().expect("the program's icon");
}
