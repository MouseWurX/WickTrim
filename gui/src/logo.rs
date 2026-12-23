//! The lamp with the scissors, from ../../docs/logo.
use egui::{ColorImage, Context, IconData, TextureHandle, TextureOptions};

fn read(png: &[u8]) -> (Vec<u8>, u32, u32) {
    let mut r = png::Decoder::new(std::io::Cursor::new(png)).read_info().expect("our own picture");
    let mut px = vec![0; r.output_buffer_size().expect("a small picture")];
    let i = r.next_frame(&mut px).expect("our own picture");
    assert_eq!((i.color_type, i.bit_depth), (png::ColorType::Rgba, png::BitDepth::Eight));
    (px, i.width, i.height)
}

/// For the title bar and the task bar. Windows shows it small, so it gets the simpler drawing.
pub fn window_icon() -> IconData {
    let (rgba, width, height) = read(if cfg!(windows) { include_bytes!("../icon/wicktrim-32.png") } else { include_bytes!("../icon/wicktrim-128.png") });
    IconData { rgba, width, height }
}

/// For the top of the page.
pub fn picture(ctx: &Context) -> TextureHandle {
    let (px, w, h) = read(include_bytes!("../icon/wicktrim-128.png"));
    ctx.load_texture("wicktrim-logo", ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px), TextureOptions::LINEAR)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_icons_are_square_and_have_clear_corners() {
        let i = super::window_icon();
        assert_eq!((i.width, i.rgba.len()), (i.height, (i.width * i.height * 4) as usize));
        assert_eq!(i.rgba[3], 0);
        assert!(i.rgba.chunks(4).any(|p| p[3] == 255));
        super::picture(&egui::Context::default());
    }
}
