//! Sharp-cornered monochrome Light/Dark palette matching Craft Launcher,
//! plus Devanagari (Hindi) and Japanese/CJK system font loading.

use std::sync::Arc;

use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Stroke,
    TextStyle, Visuals,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThemeChoice {
    #[default]
    Light,
    Dark,
}

#[allow(dead_code)]
impl ThemeChoice {
    pub fn is_dark(self) -> bool {
        matches!(self, Self::Dark)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct Tokens {
    pub dark: bool,
    pub canvas: Color32,
    pub panel: Color32,
    pub sunken: Color32,
    pub chip: Color32,
    pub ink: Color32,
    pub muted: Color32,
    pub faint: Color32,
    pub line: Color32,
    pub btn_border: Color32,
    pub line_strong: Color32,
    pub invert_bg: Color32,
    pub invert_fg: Color32,
    pub danger: Color32,
    pub danger_border: Color32,
    pub good: Color32,
    pub warn: Color32,
    pub step_active_bg: Color32,
    pub row_hover: Color32,
    pub row_sel: Color32,
}

impl Tokens {
    pub const LIGHT: Self = Self {
        dark: false,
        canvas: Color32::from_rgb(0xf2, 0xf2, 0xf0),
        panel: Color32::from_rgb(0xf6, 0xf6, 0xf4),
        sunken: Color32::from_rgb(0xff, 0xff, 0xff),
        chip: Color32::from_rgb(0xec, 0xec, 0xea),
        ink: Color32::from_rgb(0x11, 0x11, 0x11),
        muted: Color32::from_rgb(0x5c, 0x5c, 0x58),
        faint: Color32::from_rgb(0x7a, 0x7a, 0x75),
        line: Color32::from_rgb(0xd4, 0xd4, 0xcf),
        btn_border: Color32::from_rgb(0xc6, 0xc6, 0xc0),
        line_strong: Color32::from_rgb(0x9e, 0x9e, 0x98),
        invert_bg: Color32::from_rgb(0x11, 0x11, 0x11),
        invert_fg: Color32::from_rgb(0xff, 0xff, 0xff),
        danger: Color32::from_rgb(0xdc, 0x26, 0x26),
        danger_border: Color32::from_rgb(0xe4, 0xb4, 0xb4),
        good: Color32::from_rgb(0x11, 0x11, 0x11),
        warn: Color32::from_rgb(0x5c, 0x5c, 0x58),
        step_active_bg: Color32::from_rgb(0xff, 0xff, 0xff),
        row_hover: Color32::from_rgba_premultiplied(17, 17, 17, 10),
        row_sel: Color32::from_rgba_premultiplied(17, 17, 17, 20),
    };

    pub const DARK: Self = Self {
        dark: true,
        canvas: Color32::from_rgb(0x0a, 0x0a, 0x0a),
        panel: Color32::from_rgb(0x0f, 0x0f, 0x0f),
        sunken: Color32::from_rgb(0x0a, 0x0a, 0x0a),
        chip: Color32::from_rgb(0x14, 0x14, 0x14),
        ink: Color32::from_rgb(0xf2, 0xf2, 0xf2),
        muted: Color32::from_rgb(0x94, 0x94, 0x94),
        faint: Color32::from_rgb(0x73, 0x73, 0x73),
        line: Color32::from_rgb(0x24, 0x24, 0x24),
        btn_border: Color32::from_rgb(0x2e, 0x2e, 0x2e),
        line_strong: Color32::from_rgb(0x4d, 0x4d, 0x4d),
        invert_bg: Color32::from_rgb(0xf2, 0xf2, 0xf2),
        invert_fg: Color32::from_rgb(0x0a, 0x0a, 0x0a),
        danger: Color32::from_rgb(0xf8, 0x71, 0x71),
        danger_border: Color32::from_rgb(0x5c, 0x28, 0x28),
        good: Color32::from_rgb(0xf2, 0xf2, 0xf2),
        warn: Color32::from_rgb(0xc8, 0xc8, 0xc8),
        step_active_bg: Color32::from_rgb(0x18, 0x18, 0x18),
        row_hover: Color32::from_rgba_premultiplied(255, 255, 255, 10),
        row_sel: Color32::from_rgba_premultiplied(255, 255, 255, 23),
    };

    pub fn of(choice: ThemeChoice) -> Self {
        if choice.is_dark() { Self::DARK } else { Self::LIGHT }
    }
}

fn build_visuals(t: &Tokens) -> Visuals {
    let mut v = if t.dark { Visuals::dark() } else { Visuals::light() };
    v.panel_fill = t.panel;
    v.window_fill = t.panel;
    v.extreme_bg_color = t.sunken;
    v.text_edit_bg_color = Some(t.sunken);
    v.faint_bg_color = t.chip;
    v.code_bg_color = t.sunken;
    v.window_stroke = Stroke::new(1.0, t.line_strong);
    v.window_corner_radius = CornerRadius::ZERO;
    v.menu_corner_radius = CornerRadius::ZERO;
    v.override_text_color = Some(t.ink);
    v.hyperlink_color = t.ink;
    v.selection.bg_fill = if t.dark {
        Color32::from_rgba_unmultiplied(255, 255, 255, 36)
    } else {
        Color32::from_rgba_unmultiplied(17, 17, 17, 26)
    };
    v.selection.stroke = Stroke::new(1.0, t.line_strong);
    v.error_fg_color = t.danger;
    v.warn_fg_color = t.muted;

    for (w, fill, stroke, fg) in [
        (&mut v.widgets.noninteractive, t.panel, t.line, t.muted),
        (&mut v.widgets.inactive, t.panel, t.btn_border, t.ink),
        (&mut v.widgets.hovered, if t.dark { Color32::from_rgb(0x1b, 0x1b, 0x1b) } else { Color32::from_rgb(0xe8, 0xe8, 0xe4) }, t.line_strong, t.ink),
        (&mut v.widgets.active, t.chip, t.ink, t.ink),
        (&mut v.widgets.open, t.chip, t.line_strong, t.ink),
    ] {
        w.bg_fill = fill;
        w.weak_bg_fill = fill;
        w.bg_stroke = Stroke::new(1.0, stroke);
        w.corner_radius = CornerRadius::ZERO;
        w.fg_stroke = Stroke::new(1.0, fg);
        w.expansion = 0.0;
    }
    v
}

pub fn bold_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Bold".into()))
}

pub fn apply_theme(ctx: &egui::Context, choice: ThemeChoice) {
    let t = Tokens::of(choice);
    ctx.set_visuals(build_visuals(&t));
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 8.0);
        s.spacing.button_padding = egui::vec2(14.0, 8.0);
        s.spacing.interact_size.y = 32.0;
        s.spacing.window_margin = Margin::same(10);
        s.spacing.menu_margin = Margin::same(6);
        s.spacing.scroll = egui::style::ScrollStyle {
            floating: false,
            bar_width: 10.0,
            handle_min_length: 28.0,
            bar_inner_margin: 3.0,
            bar_outer_margin: 2.0,
            ..Default::default()
        };
        s.text_styles = [
            (TextStyle::Heading, bold_font(16.5)),
            (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
            (TextStyle::Button, bold_font(12.5)),
            (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(12.5, FontFamily::Monospace)),
        ]
        .into();
    });
}

/// Register Windows Segoe UI + Bold (`segoeuib.ttf`) + Devanagari (`Nirmala.ttc`) + Japanese/CJK (`YuGothR.ttc`)
/// so headings, labels, Hindi, Japanese, Chinese, and Latin text render with crisp weights cleanly on native egui.
pub fn setup_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let regular_candidates: &[(&str, &str)] = &[
        ("win_segoe", r"C:\Windows\Fonts\segoeui.ttf"),
        ("win_nirmala", r"C:\Windows\Fonts\Nirmala.ttc"),
        ("win_yugoth", r"C:\Windows\Fonts\YuGothR.ttc"),
    ];
    let mut bold_list: Vec<String> = Vec::new();
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeuib.ttf") {
        fonts.font_data.insert("win_segoe_bold".to_owned(), Arc::new(FontData::from_owned(bytes)));
        bold_list.push("win_segoe_bold".to_owned());
    }
    for (name, path) in regular_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert((*name).to_owned(), Arc::new(FontData::from_owned(bytes)));
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                fam.push((*name).to_owned());
            }
            bold_list.push((*name).to_owned());
        }
    }
    fonts.families.insert(FontFamily::Name("Bold".into()), bold_list);
    ctx.set_fonts(fonts);
}

#[cfg(windows)]
pub fn set_native_titlebar_dark(_dark: bool) {
    // DWM dark mode is handled automatically by eframe's winit window visuals on Windows 11,
    // keeping zero unsafe code in the pure-Rust frontend (`unsafe_code` not needed).
}

#[cfg(not(windows))]
pub fn set_native_titlebar_dark(_dark: bool) {}
