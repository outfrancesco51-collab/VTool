//! Compositing 3D originale VTool (MIT), zero dipendenze, core+alloc.
//!
//! Layer piani (quad) nello spazio 3D come negli editor di motion
//! graphics (concetto pubblico, nessun codice copiato da
//! Venturi/Adobe): matrici 4×4 vere, camera prospettica da focale e
//! sensore, parenting gerarchico con protezione cicli, luci
//! ambient/point/spot con falloff e cono morbido, estrusione dei
//! layer, ombre approssimate, depth of field approssimato e motion
//! blur a campioni sullo shutter.
//!
//! Convenzioni:
//! - Sistema destrorso: +X destra, +Y alto, +Z verso lo spettatore.
//!   La camera guarda lungo -Z nel suo spazio vista.
//! - Mat4 row-major (`m[riga*4+colonna]`), vettori colonna: `v' = M·v`.
//!   `a.multiply(b)` = a·b, cioè applica prima b poi a.
//! - Layer: quad nel piano XY locale, centrato sull'origine locale,
//!   faccia frontale +Z, angoli [BL, BR, TR, TL]. Doppia faccia in
//!   render (normale ribaltata verso camera per la luce).
//! - Rotazioni in gradi, destrorse; Transform3 compone
//!   T(posizione) · Rz · Ry · Rx · S(scala) · T(-anchor).
//!
//! Limiti onesti: rasterizzazione CPU a triangoli con interpolazione
//! prospettica corretta di uv/depth ma senza antialiasing; niente
//! modelli 3D, materiali PBR o riflessioni vere (solo gradiente
//! ambientale verticale come fondo); ombre = silhouette proiettata
//! con offset schermo + blur, mascherata sul layer ricevente (non
//! shadow map); DOF = blur gaussiano per layer in base alla distanza
//! dal piano di fuoco (non bokeh per-pixel); ordinamento painter
//! per centro layer (quad intersecanti possono ordinarsi male).

use alloc::{vec, vec::Vec};
use crate::audio::{cos_full, sin_full};
use crate::effects::{gaussian_blur, title_image};
use crate::{blend_pixel, clamp01, lerp, sqrt_approx, BlendMode, RgbaImage};

// ------------------------------------------------------------------ vettori

fn vsub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vadd(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn vscale(a: [f32; 3], s: f32) -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] }
fn vdot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn vcross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1],
     a[2] * b[0] - a[0] * b[2],
     a[0] * b[1] - a[1] * b[0]]
}
fn vlen(a: [f32; 3]) -> f32 { sqrt_approx(vdot(a, a)) }
fn vnorm(a: [f32; 3]) -> [f32; 3] {
    let l = vlen(a);
    if l < 1e-9 { [0.0, 0.0, 0.0] } else { vscale(a, 1.0 / l) }
}

/// atan originale: riduzione atan(x)=2·atan(x/(1+sqrt(1+x²))) due
/// volte + serie di Taylor; reciproco per |x|>1.
fn atan_approx(x: f32) -> f32 {
    let pi = core::f32::consts::PI;
    if x.is_nan() { return 0.0; }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let v = x.abs();
    if v > 1.0 {
        // atan(x) = pi/2 - atan(1/x)
        return sign * (pi / 2.0 - atan_small(1.0 / v));
    }
    sign * atan_small(v)
}
fn atan_small(mut v: f32) -> f32 {
    // due riduzioni dimezzano l'angolo: argomento finale <= ~0.13
    for _ in 0..2 {
        v = v / (1.0 + sqrt_approx(1.0 + v * v));
    }
    let v2 = v * v;
    4.0 * v * (1.0 - v2 / 3.0 + v2 * v2 / 5.0 - v2 * v2 * v2 / 7.0)
}
fn tan_approx(x: f32) -> f32 {
    let c = cos_full(x);
    if c.abs() < 1e-9 { if x >= 0.0 { 1e9 } else { -1e9 } }
    else { sin_full(x) / c }
}
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp01((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

// ------------------------------------------------------------------ Mat4

/// Matrice 4×4 row-major, vettori colonna (`v' = M·v`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 { pub m: [f32; 16] }

impl Mat4 {
    pub fn identity() -> Self {
        Self { m: [1.0, 0.0, 0.0, 0.0,
                   0.0, 1.0, 0.0, 0.0,
                   0.0, 0.0, 1.0, 0.0,
                   0.0, 0.0, 0.0, 1.0] }
    }
    pub fn from_rows(rows: [[f32; 4]; 4]) -> Self {
        let mut m = [0.0f32; 16];
        for r in 0..4 { for c in 0..4 { m[r * 4 + c] = rows[r][c]; } }
        Self { m }
    }
    pub fn at(&self, row: usize, col: usize) -> f32 { self.m[row * 4 + col] }

    /// self · other (applica prima `other`, poi `self`).
    pub fn multiply(&self, other: &Mat4) -> Mat4 {
        let mut out = [0.0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                let mut acc = 0.0f32;
                for k in 0..4 { acc += self.at(r, k) * other.at(k, c); }
                out[r * 4 + c] = acc;
            }
        }
        Mat4 { m: out }
    }

    pub fn transform_vec4(&self, v: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for r in 0..4 {
            out[r] = self.at(r, 0) * v[0] + self.at(r, 1) * v[1]
                + self.at(r, 2) * v[2] + self.at(r, 3) * v[3];
        }
        out
    }

    /// Trasforma un punto (w=1) con divisione prospettica se |w|>eps.
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let v = self.transform_vec4([p[0], p[1], p[2], 1.0]);
        if v[3].abs() > 1e-9 {
            [v[0] / v[3], v[1] / v[3], v[2] / v[3]]
        } else {
            [v[0], v[1], v[2]]
        }
    }

    /// Trasforma una direzione (w=0: niente traslazione).
    pub fn transform_direction(&self, d: [f32; 3]) -> [f32; 3] {
        let v = self.transform_vec4([d[0], d[1], d[2], 0.0]);
        [v[0], v[1], v[2]]
    }

    pub fn translation(t: [f32; 3]) -> Self {
        Self::from_rows([[1.0, 0.0, 0.0, t[0]],
                         [0.0, 1.0, 0.0, t[1]],
                         [0.0, 0.0, 1.0, t[2]],
                         [0.0, 0.0, 0.0, 1.0]])
    }
    pub fn scale(s: [f32; 3]) -> Self {
        Self::from_rows([[s[0], 0.0, 0.0, 0.0],
                         [0.0, s[1], 0.0, 0.0],
                         [0.0, 0.0, s[2], 0.0],
                         [0.0, 0.0, 0.0, 1.0]])
    }
    /// Rotazione destrorsa attorno a X, gradi: Y verso Z.
    pub fn rotation_x(deg: f32) -> Self {
        let a = deg * core::f32::consts::PI / 180.0;
        let (c, s) = (cos_full(a), sin_full(a));
        Self::from_rows([[1.0, 0.0, 0.0, 0.0],
                         [0.0, c, -s, 0.0],
                         [0.0, s, c, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])
    }
    /// Rotazione destrorsa attorno a Y, gradi: Z verso X.
    pub fn rotation_y(deg: f32) -> Self {
        let a = deg * core::f32::consts::PI / 180.0;
        let (c, s) = (cos_full(a), sin_full(a));
        Self::from_rows([[c, 0.0, s, 0.0],
                         [0.0, 1.0, 0.0, 0.0],
                         [-s, 0.0, c, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])
    }
    /// Rotazione destrorsa attorno a Z, gradi: X verso Y (antioraria
    /// guardando da +Z; sullo schermo, y in giù, appare oraria).
    pub fn rotation_z(deg: f32) -> Self {
        let a = deg * core::f32::consts::PI / 180.0;
        let (c, s) = (cos_full(a), sin_full(a));
        Self::from_rows([[c, -s, 0.0, 0.0],
                         [s, c, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0]])
    }

    /// Proiezione prospettica stile OpenGL: NDC z in [-1,1],
    /// camera che guarda -Z, w = -z_vista.
    pub fn perspective(fov_y_deg: f32, aspect: f32,
                       near: f32, far: f32) -> Self {
        let fov = fov_y_deg.clamp(1.0, 179.0) * core::f32::consts::PI / 180.0;
        let f = 1.0 / tan_approx(fov / 2.0);
        let aspect = if aspect.abs() < 1e-6 { 1.0 } else { aspect };
        let near = near.max(1e-4);
        let far = far.max(near + 1e-3);
        Self::from_rows([
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) / (near - far),
             2.0 * far * near / (near - far)],
            [0.0, 0.0, -1.0, 0.0],
        ])
    }

    /// Matrice vista: mondo -> spazio camera (camera in origine,
    /// sguardo -Z, +Y alto). Up degenere: fallback automatico.
    pub fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Self {
        let forward = vnorm(vsub(target, eye));
        let forward = if vlen(forward) < 0.5 { [0.0, 0.0, -1.0] } else { forward };
        let mut right = vcross(forward, up);
        if vlen(right) < 1e-6 {
            right = vcross(forward, [0.0, 0.0, 1.0]);
        }
        if vlen(right) < 1e-6 {
            right = vcross(forward, [1.0, 0.0, 0.0]);
        }
        let right = vnorm(right);
        let true_up = vcross(right, forward);
        Self::from_rows([
            [right[0], right[1], right[2], -vdot(right, eye)],
            [true_up[0], true_up[1], true_up[2], -vdot(true_up, eye)],
            [-forward[0], -forward[1], -forward[2], vdot(forward, eye)],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Inversa generale (Gauss-Jordan con pivot parziale).
    /// None se singolare.
    pub fn inverse(&self) -> Option<Mat4> {
        let mut a = [[0.0f32; 8]; 4];
        for r in 0..4 {
            for c in 0..4 { a[r][c] = self.at(r, c); }
            a[r][4 + r] = 1.0;
        }
        for col in 0..4 {
            // pivot: riga con |valore| massimo dalla diagonale in giù
            let mut pivot = col;
            for r in col + 1..4 {
                if a[r][col].abs() > a[pivot][col].abs() { pivot = r; }
            }
            if a[pivot][col].abs() < 1e-10 { return None; }
            if pivot != col { a.swap(col, pivot); }
            let d = a[col][col];
            for c in 0..8 { a[col][c] /= d; }
            for r in 0..4 {
                if r != col && a[r][col] != 0.0 {
                    let factor = a[r][col];
                    for c in 0..8 { a[r][c] -= factor * a[col][c]; }
                }
            }
        }
        let mut rows = [[0.0f32; 4]; 4];
        for r in 0..4 { for c in 0..4 { rows[r][c] = a[r][4 + c]; } }
        Some(Mat4::from_rows(rows))
    }

    /// Inversa per matrici affini (ultima riga 0,0,0,1): inversa 3×3
    /// via aggiunta + traslazione. None se parte lineare singolare.
    pub fn inverse_affine(&self) -> Option<Mat4> {
        let (a, b, c) = (self.at(0, 0), self.at(0, 1), self.at(0, 2));
        let (d, e, f) = (self.at(1, 0), self.at(1, 1), self.at(1, 2));
        let (g, h, i) = (self.at(2, 0), self.at(2, 1), self.at(2, 2));
        let det = a * (e * i - f * h) - b * (d * i - f * g)
            + c * (d * h - e * g);
        if det.abs() < 1e-12 { return None; }
        let inv_det = 1.0 / det;
        let r00 = (e * i - f * h) * inv_det;
        let r01 = (c * h - b * i) * inv_det;
        let r02 = (b * f - c * e) * inv_det;
        let r10 = (f * g - d * i) * inv_det;
        let r11 = (a * i - c * g) * inv_det;
        let r12 = (c * d - a * f) * inv_det;
        let r20 = (d * h - e * g) * inv_det;
        let r21 = (b * g - a * h) * inv_det;
        let r22 = (a * e - b * d) * inv_det;
        let t = [self.at(0, 3), self.at(1, 3), self.at(2, 3)];
        let it = [-(r00 * t[0] + r01 * t[1] + r02 * t[2]),
                  -(r10 * t[0] + r11 * t[1] + r12 * t[2]),
                  -(r20 * t[0] + r21 * t[1] + r22 * t[2])];
        Some(Mat4::from_rows([
            [r00, r01, r02, it[0]],
            [r10, r11, r12, it[1]],
            [r20, r21, r22, it[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]))
    }
}

impl Default for Mat4 {
    fn default() -> Self { Self::identity() }
}

// ------------------------------------------------------------------ transform

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform3 {
    pub position: [f32; 3],
    /// Gradi, ordine di applicazione Rx poi Ry poi Rz (matrice
    /// Rz·Ry·Rx): convenzione documentata, stabile per l'animazione.
    pub rotation_deg: [f32; 3],
    pub scale: [f32; 3],
    /// Punto locale che resta fermo sotto rotazione/scala.
    pub anchor: [f32; 3],
}

impl Default for Transform3 {
    fn default() -> Self {
        Self { position: [0.0; 3], rotation_deg: [0.0; 3],
               scale: [1.0; 3], anchor: [0.0; 3] }
    }
}

impl Transform3 {
    pub fn new(position: [f32; 3]) -> Self {
        Self { position, ..Self::default() }
    }
    /// T(position) · Rz · Ry · Rx · S(scale) · T(-anchor)
    pub fn matrix(&self) -> Mat4 {
        Mat4::translation(self.position)
            .multiply(&Mat4::rotation_z(self.rotation_deg[2]))
            .multiply(&Mat4::rotation_y(self.rotation_deg[1]))
            .multiply(&Mat4::rotation_x(self.rotation_deg[0]))
            .multiply(&Mat4::scale(self.scale))
            .multiply(&Mat4::translation(vscale(self.anchor, -1.0)))
    }
}

// ------------------------------------------------------------------ layer

#[derive(Clone, Debug, PartialEq)]
pub struct Layer3D {
    pub id: u64,
    pub name: alloc::string::String,
    pub transform: Transform3,
    /// Dimensioni del quad in unità mondo.
    pub width: f32,
    pub height: f32,
    pub color: [f32; 4],
    pub opacity: f32,
    pub parent: Option<u64>,
    /// Null object: non renderizzato, trasforma i figli.
    pub is_null: bool,
    /// Se non vuoto: titolo bianco sul quad (texture procedurale).
    pub text: alloc::string::String,
    /// Estrusione lungo -Z locale (0 = piano).
    pub extrude_depth: f32,
    pub cast_shadow: bool,
    pub receive_shadow: bool,
}

impl Layer3D {
    pub fn new(id: u64, name: &str, width: f32, height: f32,
               color: [f32; 4]) -> Self {
        Self { id, name: alloc::string::String::from(name),
               transform: Transform3::default(),
               width, height, color, opacity: 1.0, parent: None,
               is_null: false, text: alloc::string::String::new(),
               extrude_depth: 0.0, cast_shadow: false,
               receive_shadow: false }
    }
    pub fn null(id: u64, name: &str, position: [f32; 3]) -> Self {
        let mut layer = Self::new(id, name, 0.0, 0.0, [0.0; 4]);
        layer.is_null = true;
        layer.transform.position = position;
        layer
    }
    /// Angoli locali [BL, BR, TR, TL] a z locale dato.
    pub fn local_corners(&self, z: f32) -> [[f32; 3]; 4] {
        let (hw, hh) = (self.width / 2.0, self.height / 2.0);
        [[-hw, -hh, z], [hw, -hh, z], [hw, hh, z], [-hw, hh, z]]
    }
}

// ------------------------------------------------------------------ camera

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera3D {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub focal_length_mm: f32,
    /// Apertura f-number: piccola = DOF shallow (blur forte fuori fuoco).
    pub aperture: f32,
    /// Distanza del piano di fuoco dalla camera (unità mondo).
    pub focus_distance: f32,
    pub sensor_width_mm: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self { position: [0.0, 0.0, 10.0], target: [0.0, 0.0, 0.0],
               focal_length_mm: 35.0, aperture: 4.0,
               focus_distance: 10.0, sensor_width_mm: 36.0 }
    }
}

/// Near/far fissi documentati (niente campi extra nella struct).
pub const CAMERA_NEAR: f32 = 0.1;
pub const CAMERA_FAR: f32 = 1000.0;

impl Camera3D {
    pub fn new(position: [f32; 3], target: [f32; 3]) -> Self {
        let focus = vlen(vsub(target, position));
        Self { position, target, focus_distance: focus.max(0.1),
               ..Self::default() }
    }
    /// FOV verticale da focale/sensore: altezza sensore =
    /// sensor_width/aspect, fov_y = 2·atan(h_sensore/(2·focale)).
    pub fn fov_y_deg(&self, aspect: f32) -> f32 {
        let aspect = if aspect.abs() < 1e-6 { 1.0 } else { aspect.abs() };
        let sensor_h = self.sensor_width_mm.max(0.1) / aspect;
        let focal = self.focal_length_mm.max(0.1);
        2.0 * atan_approx(sensor_h / (2.0 * focal))
            * 180.0 / core::f32::consts::PI
    }
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at(self.position, self.target, [0.0, 1.0, 0.0])
    }
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective(self.fov_y_deg(aspect), aspect,
                          CAMERA_NEAR, CAMERA_FAR)
    }
    /// Proietta un punto mondo: (x, y in pixel viewport, depth =
    /// distanza lungo l'asse vista, positiva davanti). None se
    /// dietro il piano near o dietro la camera.
    pub fn project(&self, point: [f32; 3],
                   viewport_w: u32, viewport_h: u32)
        -> Option<(f32, f32, f32)> {
        if viewport_w == 0 || viewport_h == 0 { return None; }
        let aspect = viewport_w as f32 / viewport_h as f32;
        let view_p = self.view_matrix().transform_point(point);
        let depth = -view_p[2];
        if depth <= CAMERA_NEAR { return None; }
        let clip = self.projection_matrix(aspect)
            .transform_vec4([view_p[0], view_p[1], view_p[2], 1.0]);
        if clip[3].abs() < 1e-9 { return None; }
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        Some(((ndc_x * 0.5 + 0.5) * viewport_w as f32,
              (1.0 - (ndc_y * 0.5 + 0.5)) * viewport_h as f32,
              depth))
    }
}

// ------------------------------------------------------------------ luci

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind { Ambient, Point, Spot }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light3D {
    pub kind: LightKind,
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    /// Raggio di falloff point/spot: attenuazione 1/(1+(d/range)²).
    /// range <= 0 = nessuna attenuazione con la distanza.
    pub range: f32,
    /// Semi-angolo del cono spot in gradi (bordo morbido dal 70%).
    pub cone_deg: f32,
    /// Direzione del cono spot (non deve essere normalizzata).
    pub direction: [f32; 3],
}

impl Light3D {
    pub fn ambient(color: [f32; 3], intensity: f32) -> Self {
        Self { kind: LightKind::Ambient, position: [0.0; 3], color,
               intensity, range: 0.0, cone_deg: 0.0,
               direction: [0.0, 0.0, -1.0] }
    }
    pub fn point(position: [f32; 3], color: [f32; 3],
                 intensity: f32, range: f32) -> Self {
        Self { kind: LightKind::Point, position, color, intensity,
               range, cone_deg: 0.0, direction: [0.0, 0.0, -1.0] }
    }
    pub fn spot(position: [f32; 3], direction: [f32; 3],
                color: [f32; 3], intensity: f32, range: f32,
                cone_deg: f32) -> Self {
        Self { kind: LightKind::Spot, position, color, intensity,
               range, cone_deg, direction }
    }

    /// Contributo luminoso RGB in un punto con normale data
    /// (diffuse lambertiano; ambient ignora normale/distanza).
    pub fn illumination(&self, point: [f32; 3], normal: [f32; 3])
        -> [f32; 3] {
        let base = vscale(self.color, self.intensity.max(0.0));
        match self.kind {
            LightKind::Ambient => base,
            LightKind::Point | LightKind::Spot => {
                let to_light = vsub(self.position, point);
                let dist = vlen(to_light);
                if dist < 1e-9 { return base; }
                let l = vscale(to_light, 1.0 / dist);
                let diffuse = vdot(vnorm(normal), l).max(0.0);
                let falloff = if self.range > 0.0 {
                    let r = dist / self.range;
                    1.0 / (1.0 + r * r)
                } else { 1.0 };
                let mut k = diffuse * falloff;
                if self.kind == LightKind::Spot {
                    // coseno tra direzione cono e direzione al punto
                    let cone_dir = vnorm(self.direction);
                    let to_point = vscale(vsub(point, self.position),
                                          1.0 / dist);
                    let cos_angle = vdot(cone_dir, to_point);
                    let cone = self.cone_deg.clamp(0.1, 179.0)
                        * core::f32::consts::PI / 180.0;
                    let outer = cos_full(cone);
                    let inner = cos_full(cone * 0.7);
                    k *= smoothstep(outer, inner, cos_angle);
                }
                vscale(base, k)
            }
        }
    }
}

// ------------------------------------------------------------------ scena

#[derive(Clone, Debug)]
pub struct Scene3D {
    pub layers: Vec<Layer3D>,
    pub camera: Camera3D,
    pub lights: Vec<Light3D>,
    /// Sfondo: alpha >= 1 = colore pieno; alpha < 1 = gradiente
    /// ambientale verticale con questo colore composito sopra.
    pub background: [f32; 4],
    /// Angolo otturatore per il motion blur (180 = mezzo frame).
    pub shutter_angle_deg: f32,
}

impl Default for Scene3D {
    fn default() -> Self {
        Self { layers: Vec::new(), camera: Camera3D::default(),
               lights: Vec::new(), background: [0.05, 0.06, 0.09, 1.0],
               shutter_angle_deg: 180.0 }
    }
}

impl Scene3D {
    pub fn new() -> Self { Self::default() }

    pub fn layer(&self, id: u64) -> Option<&Layer3D> {
        self.layers.iter().find(|l| l.id == id)
    }

    /// Matrice mondo con parenting ricorsivo:
    /// world = world(genitore) · locale. None se layer/genitore
    /// mancante o ciclo di parent (mai loop infinito).
    pub fn world_matrix(&self, layer_id: u64) -> Option<Mat4> {
        let mut chain: Vec<&Layer3D> = Vec::new();
        let mut current = self.layer(layer_id)?;
        loop {
            if chain.iter().any(|l| l.id == current.id) {
                return None; // ciclo parent
            }
            chain.push(current);
            match current.parent {
                None => break,
                Some(parent_id) => current = self.layer(parent_id)?,
            }
        }
        let mut world = Mat4::identity();
        for layer in chain.iter().rev() {
            world = world.multiply(&layer.transform.matrix());
        }
        Some(world)
    }

    pub fn layer_center_world(&self, id: u64) -> Option<[f32; 3]> {
        Some(self.world_matrix(id)?.transform_point([0.0, 0.0, 0.0]))
    }

    /// Angoli mondo della faccia frontale [BL, BR, TR, TL].
    pub fn layer_corners_world(&self, id: u64) -> Option<[[f32; 3]; 4]> {
        let layer = self.layer(id)?;
        let world = self.world_matrix(id)?;
        let mut out = [[0.0f32; 3]; 4];
        for (i, corner) in layer.local_corners(0.0).iter().enumerate() {
            out[i] = world.transform_point(*corner);
        }
        Some(out)
    }

    /// Id ordinati lontano -> vicino rispetto alla camera (ordine
    /// painter). Include i null; esclude layer con parent rotto/ciclo.
    pub fn depth_sorted_ids(&self) -> Vec<u64> {
        let mut with_depth: Vec<(u64, f32)> = self.layers.iter()
            .filter_map(|l| {
                let center = self.layer_center_world(l.id)?;
                Some((l.id, vlen(vsub(center, self.camera.position))))
            })
            .collect();
        // sort stabile decrescente (insertion: n layer piccolo)
        for i in 1..with_depth.len() {
            let mut j = i;
            while j > 0 && with_depth[j - 1].1 < with_depth[j].1 {
                with_depth.swap(j - 1, j);
                j -= 1;
            }
        }
        with_depth.into_iter().map(|(id, _)| id).collect()
    }

    fn total_illumination(&self, point: [f32; 3], normal: [f32; 3])
        -> [f32; 3] {
        if self.lights.is_empty() {
            return [1.0, 1.0, 1.0]; // nessuna luce = fullbright
        }
        let mut acc = [0.0f32; 3];
        for light in &self.lights {
            let c = light.illumination(point, normal);
            acc = vadd(acc, c);
        }
        acc
    }

    fn background_image(&self, width: u32, height: u32) -> RgbaImage {
        let mut img = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
        // gradiente ambientale verticale (cielo/orizzonte/terra)
        let top = [0.10f32, 0.13, 0.20];
        let horizon = [0.34f32, 0.37, 0.44];
        let bottom = [0.04f32, 0.04, 0.06];
        for y in 0..height {
            let t = if height > 1 { y as f32 / (height - 1) as f32 }
                    else { 0.0 };
            let env = if t < 0.5 {
                [lerp(top[0], horizon[0], t * 2.0),
                 lerp(top[1], horizon[1], t * 2.0),
                 lerp(top[2], horizon[2], t * 2.0)]
            } else {
                [lerp(horizon[0], bottom[0], (t - 0.5) * 2.0),
                 lerp(horizon[1], bottom[1], (t - 0.5) * 2.0),
                 lerp(horizon[2], bottom[2], (t - 0.5) * 2.0)]
            };
            let a = clamp01(self.background[3]);
            let px = [lerp(env[0], self.background[0], a),
                      lerp(env[1], self.background[1], a),
                      lerp(env[2], self.background[2], a), 1.0];
            for x in 0..width { img.set(x, y, px); }
        }
        img
    }

    /// Rasterizza un layer su immagine trasparente (faccia + eventuali
    /// facce laterali di estrusione, più scure). None se null, dietro
    /// camera o parent rotto.
    fn render_layer_image(&self, layer: &Layer3D,
                          width: u32, height: u32) -> Option<RgbaImage> {
        if layer.is_null || layer.width <= 0.0 || layer.height <= 0.0 {
            return None;
        }
        let world = self.world_matrix(layer.id)?;
        let center = world.transform_point([0.0, 0.0, 0.0]);
        // normale frontale mondo, ribaltata verso camera (doppia faccia)
        let mut normal = vnorm(world.transform_direction([0.0, 0.0, 1.0]));
        let to_camera = vnorm(vsub(self.camera.position, center));
        if vdot(normal, to_camera) < 0.0 { normal = vscale(normal, -1.0); }
        let light = self.total_illumination(center, normal);
        let lit = [clamp01(layer.color[0] * light[0]),
                   clamp01(layer.color[1] * light[1]),
                   clamp01(layer.color[2] * light[2])];
        let alpha = clamp01(layer.color[3] * layer.opacity);

        // texture titolo procedurale (bianco su trasparente)
        let texture = if layer.text.is_empty() { None } else {
            Some(title_image(384, 192, &layer.text, 6,
                             [1.0, 1.0, 1.0, 1.0], [0.0; 4]))
        };

        let mut img = RgbaImage::new(width, height, [0.0; 4]);
        let project_quad = |corners: [[f32; 3]; 4]|
            -> Option<[(f32, f32, f32); 4]> {
            let mut out = [(0.0f32, 0.0f32, 0.0f32); 4];
            for (i, c) in corners.iter().enumerate() {
                out[i] = self.camera.project(*c, width, height)?;
            }
            Some(out)
        };

        // facce laterali di estrusione (da z=0 a z=-depth locale),
        // ombreggiate più scure e con la loro normale di bordo
        if layer.extrude_depth > 0.001 {
            let front = layer.local_corners(0.0);
            let back = layer.local_corners(-layer.extrude_depth);
            let edge_normals = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
            for edge in 0..4 {
                let next = (edge + 1) % 4;
                let quad_local = [front[edge], front[next],
                                  back[next], back[edge]];
                let mut quad_world = [[0.0f32; 3]; 4];
                for (i, c) in quad_local.iter().enumerate() {
                    quad_world[i] = world.transform_point(*c);
                }
                if let Some(screen) = project_quad(quad_world) {
                    let en = vnorm(world.transform_direction(
                        edge_normals[edge]));
                    let el = self.total_illumination(center, en);
                    // fattore 0.55: i lati leggono come spessore
                    let side = [clamp01(layer.color[0] * el[0] * 0.55),
                                clamp01(layer.color[1] * el[1] * 0.55),
                                clamp01(layer.color[2] * el[2] * 0.55)];
                    rasterize_quad(&mut img, screen, |_, _| {
                        [side[0], side[1], side[2], alpha]
                    });
                }
            }
        }

        // faccia frontale con uv prospettico-corrette
        let front_world = self.layer_corners_world(layer.id)?;
        let screen = project_quad(front_world)?;
        // uv angoli [BL, BR, TR, TL] con v=1 in alto (texture y giù)
        let uvs = [(0.0f32, 1.0f32), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)];
        rasterize_quad_uv(&mut img, screen, uvs, |u, v| {
            match &texture {
                None => [lit[0], lit[1], lit[2], alpha],
                Some(tex) => {
                    let t = tex.sample_bilinear(
                        u * (tex.width - 1) as f32,
                        v * (tex.height - 1) as f32);
                    // testo bianco illuminato sopra il colore del quad
                    let k = clamp01(t[3]);
                    [clamp01(lerp(lit[0], light[0].min(1.0), k)),
                     clamp01(lerp(lit[1], light[1].min(1.0), k)),
                     clamp01(lerp(lit[2], light[2].min(1.0), k)),
                     alpha]
                }
            }
        });
        Some(img)
    }

    /// Sigma DOF per un layer: 0 al piano di fuoco, cresce con
    /// |depth-focus| e con apertura larga (f-number piccolo).
    fn dof_sigma(&self, layer_id: u64) -> f32 {
        let center = match self.layer_center_world(layer_id) {
            Some(c) => c,
            None => return 0.0,
        };
        let depth = vlen(vsub(center, self.camera.position));
        let focus = self.camera.focus_distance.max(0.1);
        let coc = clamp01((depth - focus).abs() / (focus * 0.6));
        let aperture_factor = (4.0 / self.camera.aperture.max(0.7)).min(4.0);
        (coc * aperture_factor * 2.0).min(6.0)
    }

    /// Render completo: fondo ambientale, layer lontano->vicino,
    /// ombre approssimate sui riceventi, DOF per layer.
    pub fn render(&self, width: u32, height: u32) -> RgbaImage {
        if width == 0 || height == 0 {
            return RgbaImage::new(width.max(1), height.max(1), [0.0; 4]);
        }
        let mut frame = self.background_image(width, height);
        let order = self.depth_sorted_ids();
        // immagini layer pre-renderizzate (per ombre/DOF/coverage)
        let mut images: Vec<(u64, RgbaImage)> = Vec::new();
        for &id in &order {
            if let Some(layer) = self.layer(id) {
                if let Some(img) = self.render_layer_image(layer, width, height) {
                    images.push((id, img));
                }
            }
        }
        let depth_of = |id: u64| -> f32 {
            self.layer_center_world(id)
                .map(|c| vlen(vsub(c, self.camera.position)))
                .unwrap_or(f32::MAX)
        };

        for &id in &order {
            let layer = match self.layer(id) { Some(l) => l, None => continue };
            let img = match images.iter().find(|(iid, _)| *iid == id) {
                Some((_, img)) => img.clone(),
                None => continue,
            };
            // DOF: blur del layer separato; prima riempi i pixel
            // trasparenti col colore del layer per evitare aloni neri
            let sigma = self.dof_sigma(id);
            let img = if sigma > 0.35 {
                let mut filled = img.clone();
                for px in filled.pixels.iter_mut() {
                    if px[3] < 0.01 {
                        *px = [layer.color[0], layer.color[1],
                               layer.color[2], 0.0];
                    }
                }
                gaussian_blur(&filled, sigma)
            } else { img };
            composite_over(&mut frame, &img);

            // Ombre approssimate: silhouette dei caster più vicini,
            // offset schermo in basso a destra + blur, mascherata
            // dalla coverage di questo ricevente. Non è una shadow
            // map: direzione/forma sono stilizzate e dichiarate.
            if layer.receive_shadow {
                let receiver_depth = depth_of(id);
                let coverage = images.iter()
                    .find(|(iid, _)| *iid == id).map(|(_, i)| i.clone());
                if let Some(coverage) = coverage {
                    for caster in &self.layers {
                        if !caster.cast_shadow || caster.id == id
                            || depth_of(caster.id) >= receiver_depth {
                            continue;
                        }
                        if let Some((_, caster_img)) = images.iter()
                            .find(|(iid, _)| *iid == caster.id) {
                            let shadow = shadow_silhouette(
                                caster_img, &coverage,
                                (width as f32 * 0.025) as i32 + 2,
                                (height as f32 * 0.04) as i32 + 2);
                            composite_over(&mut frame,
                                           &gaussian_blur(&shadow, 2.0));
                        }
                    }
                }
            }
        }
        frame
    }

    /// Motion blur: campiona la scena traslata nel tempo di esposizione
    /// (dt · shutter/360) e media i frame. `velocity` dà la velocità
    /// mondo (unità/secondo) di ogni layer; è applicata alla posizione
    /// locale di ciascun layer (per i figli si somma a quella del
    /// genitore: dare velocità solo alle radici per moto rigido).
    pub fn render_with_motion_blur<F: Fn(&Layer3D) -> [f32; 3]>(
        &self, width: u32, height: u32, samples: u32, dt: f32,
        velocity: F) -> RgbaImage {
        let samples = samples.clamp(1, 32);
        let exposure = dt * clamp01(self.shutter_angle_deg / 360.0);
        if samples == 1 || exposure.abs() < 1e-9 {
            return self.render(width, height);
        }
        let mut acc: Option<RgbaImage> = None;
        for i in 0..samples {
            // campioni centrati sull'esposizione: -exp/2 .. +exp/2
            let offset = ((i as f32 + 0.5) / samples as f32 - 0.5) * exposure;
            let mut scene = self.clone();
            for layer in scene.layers.iter_mut() {
                let v = velocity(layer);
                layer.transform.position = vadd(
                    layer.transform.position, vscale(v, offset));
            }
            let frame = scene.render(width, height);
            match &mut acc {
                None => acc = Some(frame),
                Some(total) => {
                    for (o, p) in total.pixels.iter_mut()
                        .zip(frame.pixels.iter()) {
                        for c in 0..4 { o[c] += p[c]; }
                    }
                }
            }
        }
        let mut out = acc.unwrap_or_else(|| self.render(width, height));
        let inv = 1.0 / samples as f32;
        for px in out.pixels.iter_mut() {
            for c in 0..4 { px[c] = clamp01(px[c] * inv); }
        }
        out
    }
}

/// Composita `top` sopra `frame` (alpha normale).
fn composite_over(frame: &mut RgbaImage, top: &RgbaImage) {
    for y in 0..frame.height as i32 {
        for x in 0..frame.width as i32 {
            let t = top.get(x, y);
            if t[3] > 0.001 {
                let base = frame.get(x, y);
                frame.set(x as u32, y as u32,
                          blend_pixel(base, t, BlendMode::Normal, 1.0));
            }
        }
    }
}

/// Silhouette nera del caster spostata di (dx,dy), ritagliata sulla
/// coverage alpha del ricevente.
fn shadow_silhouette(caster: &RgbaImage, coverage: &RgbaImage,
                     dx: i32, dy: i32) -> RgbaImage {
    let mut out = RgbaImage::new(caster.width, caster.height, [0.0; 4]);
    for y in 0..caster.height as i32 {
        for x in 0..caster.width as i32 {
            let src = caster.get(x - dx, y - dy);
            let cov = coverage.get(x, y)[3];
            let a = clamp01(src[3]) * clamp01(cov) * 0.38;
            if a > 0.001 {
                out.set(x as u32, y as u32, [0.0, 0.0, 0.0, a]);
            }
        }
    }
    out
}

/// Rasterizza un quad schermo (2 triangoli, baricentriche) con colore
/// da uv prospettico-corrette: interpola u/depth, v/depth, 1/depth.
fn rasterize_quad_uv<F: Fn(f32, f32) -> [f32; 4]>(
    img: &mut RgbaImage, screen: [(f32, f32, f32); 4],
    uvs: [(f32, f32); 4], shade: F) {
    let tris = [(0usize, 1usize, 2usize), (0, 2, 3)];
    for (ia, ib, ic) in tris {
        let (a, b, c) = (screen[ia], screen[ib], screen[ic]);
        let (ua, ub, uc) = (uvs[ia], uvs[ib], uvs[ic]);
        let min_x = a.0.min(b.0).min(c.0).floor().max(0.0) as i32;
        let max_x = a.0.max(b.0).max(c.0).ceil()
            .min(img.width as f32 - 1.0) as i32;
        let min_y = a.1.min(b.1).min(c.1).floor().max(0.0) as i32;
        let max_y = a.1.max(b.1).max(c.1).ceil()
            .min(img.height as f32 - 1.0) as i32;
        let denom = (b.1 - c.1) * (a.0 - c.0) + (c.0 - b.0) * (a.1 - c.1);
        if denom.abs() < 1e-9 { continue; }
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let wa = ((b.1 - c.1) * (px - c.0)
                          + (c.0 - b.0) * (py - c.1)) / denom;
                let wb = ((c.1 - a.1) * (px - c.0)
                          + (a.0 - c.0) * (py - c.1)) / denom;
                let wc = 1.0 - wa - wb;
                if wa < -0.001 || wb < -0.001 || wc < -0.001 { continue; }
                // interpolazione prospettico-corretta via 1/depth
                let inv_a = 1.0 / a.2.max(1e-6);
                let inv_b = 1.0 / b.2.max(1e-6);
                let inv_c = 1.0 / c.2.max(1e-6);
                let inv = wa * inv_a + wb * inv_b + wc * inv_c;
                if inv.abs() < 1e-12 { continue; }
                let u = (wa * ua.0 * inv_a + wb * ub.0 * inv_b
                         + wc * uc.0 * inv_c) / inv;
                let v = (wa * ua.1 * inv_a + wb * ub.1 * inv_b
                         + wc * uc.1 * inv_c) / inv;
                let color = shade(clamp01(u), clamp01(v));
                // alpha normale sopra il contenuto già nel layer
                // (facce laterali sotto la frontale, ecc.)
                let base = img.get(x, y);
                img.set(x as u32, y as u32,
                        blend_pixel(base, color, BlendMode::Normal, 1.0));
            }
        }
    }
}

fn rasterize_quad<F: Fn(f32, f32) -> [f32; 4]>(
    img: &mut RgbaImage, screen: [(f32, f32, f32); 4], shade: F) {
    rasterize_quad_uv(img, screen,
                      [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)],
                      shade)
}

// ------------------------------------------------------------------ demo

/// Scena demo: pannello di fondo ricevente, forma estrusa, titolo 3D,
/// null con figlio, luci ambient+point+spot, fondo ambientale.
pub fn demo_scene3d() -> Scene3D {
    let mut scene = Scene3D::new();
    scene.camera = Camera3D {
        position: [0.0, 0.6, 11.0],
        target: [0.0, 0.0, 0.0],
        focal_length_mm: 32.0,
        aperture: 4.0,
        focus_distance: 11.0,
        sensor_width_mm: 36.0,
    };
    scene.background = [0.05, 0.06, 0.10, 0.55]; // gradiente env visibile
    scene.shutter_angle_deg = 180.0;

    let mut back = Layer3D::new(1, "Pannello fondo", 9.5, 5.2,
                                [0.16, 0.20, 0.28, 1.0]);
    back.transform.position = [0.0, 0.0, -2.5];
    back.receive_shadow = true;

    let mut shape = Layer3D::new(2, "Forma estrusa", 2.6, 2.6,
                                 [0.85, 0.32, 0.22, 1.0]);
    shape.transform.position = [-2.0, -0.1, 0.0];
    shape.transform.rotation_deg = [8.0, -20.0, 0.0];
    shape.extrude_depth = 0.8;
    shape.cast_shadow = true;

    let mut title = Layer3D::new(3, "Titolo 3D", 3.8, 1.7,
                                 [0.08, 0.08, 0.11, 1.0]);
    title.transform.position = [1.8, 0.6, 0.6];
    title.transform.rotation_deg = [0.0, 14.0, 0.0];
    title.text = alloc::string::String::from("VTOOL 3D");
    title.extrude_depth = 0.25;
    title.cast_shadow = true;

    let mut null = Layer3D::null(4, "Null barra", [0.0, -1.7, 1.2]);
    null.transform.rotation_deg = [0.0, 0.0, 5.0];

    let mut bar = Layer3D::new(5, "Barra (figlia del null)", 3.4, 0.38,
                               [0.92, 0.92, 0.95, 1.0]);
    bar.parent = Some(4);
    bar.cast_shadow = true;

    scene.layers = vec![back, shape, title, null, bar];
    scene.lights = vec![
        Light3D::ambient([1.0, 1.0, 1.0], 0.38),
        Light3D::point([4.0, 3.0, 6.0], [1.0, 0.92, 0.82], 1.25, 18.0),
        Light3D::spot([-5.0, 4.0, 7.0], [0.45, -0.35, -0.82],
                      [0.82, 0.88, 1.0], 1.0, 26.0, 30.0),
    ];
    scene
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn close(a: f32, b: f32, eps: f32) -> bool { (a - b).abs() <= eps }
    fn close3(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        close(a[0], b[0], eps) && close(a[1], b[1], eps)
            && close(a[2], b[2], eps)
    }

    #[test]
    fn mat4_identity_multiply_rotation90() {
        let p = [1.5f32, -2.0, 3.0];
        assert!(close3(Mat4::identity().transform_point(p), p, 1e-6));
        // T · S applica prima la scala: (1,1,1) -> scala2 -> +10 x
        let m = Mat4::translation([10.0, 0.0, 0.0])
            .multiply(&Mat4::scale([2.0, 2.0, 2.0]));
        assert!(close3(m.transform_point([1.0, 1.0, 1.0]),
                       [12.0, 2.0, 2.0], 1e-5));
        // rotazioni 90° destrorse
        assert!(close3(Mat4::rotation_z(90.0).transform_point([1.0, 0.0, 0.0]),
                       [0.0, 1.0, 0.0], 1e-5));
        assert!(close3(Mat4::rotation_y(90.0).transform_point([0.0, 0.0, 1.0]),
                       [1.0, 0.0, 0.0], 1e-5));
        assert!(close3(Mat4::rotation_x(90.0).transform_point([0.0, 1.0, 0.0]),
                       [0.0, 0.0, 1.0], 1e-5));
        // direzione: la traslazione non la tocca
        assert!(close3(m.transform_direction([1.0, 0.0, 0.0]),
                       [2.0, 0.0, 0.0], 1e-5));
        // anchor: T(pos)·R·S·T(-anchor) manda l'anchor locale sulla
        // position e ruota il resto attorno a quel punto
        let tr = Transform3 { position: [5.0, 0.0, 0.0],
                              rotation_deg: [0.0, 0.0, 90.0],
                              scale: [1.0; 3], anchor: [1.0, 0.0, 0.0] };
        assert!(close3(tr.matrix().transform_point([1.0, 0.0, 0.0]),
                       [5.0, 0.0, 0.0], 1e-5));
        assert!(close3(tr.matrix().transform_point([2.0, 0.0, 0.0]),
                       [5.0, 1.0, 0.0], 1e-5));
    }

    #[test]
    fn mat4_inverse_general_and_affine() {
        let m = Mat4::translation([3.0, -1.0, 2.0])
            .multiply(&Mat4::rotation_y(35.0))
            .multiply(&Mat4::rotation_x(-12.0))
            .multiply(&Mat4::scale([2.0, 0.5, 1.5]));
        for inv in [m.inverse().unwrap(), m.inverse_affine().unwrap()] {
            let should_be_i = m.multiply(&inv);
            for r in 0..4 {
                for c in 0..4 {
                    let expected = if r == c { 1.0 } else { 0.0 };
                    assert!(close(should_be_i.at(r, c), expected, 1e-4),
                            "({r},{c}) = {}", should_be_i.at(r, c));
                }
            }
        }
        // anche la prospettica è invertibile in generale
        let proj = Mat4::perspective(50.0, 1.78, 0.1, 100.0);
        let inv = proj.inverse().unwrap();
        let p = [0.5f32, -0.25, -5.0];
        let clip = proj.transform_point(p);
        assert!(close3(inv.transform_point(clip), p, 1e-3));
        // singolare: scala zero
        assert!(Mat4::scale([0.0, 1.0, 1.0]).inverse().is_none());
        assert!(Mat4::scale([0.0, 1.0, 1.0]).inverse_affine().is_none());
    }

    #[test]
    fn camera_projection_front_behind_and_fov_from_focal() {
        let cam = Camera3D::new([0.0, 0.0, 10.0], [0.0, 0.0, 0.0]);
        let center = cam.project([0.0, 0.0, 0.0], 320, 180).unwrap();
        assert!(close(center.0, 160.0, 1.0) && close(center.1, 90.0, 1.0));
        assert!(close(center.2, 10.0, 0.01));
        // punto a destra/alto: x schermo maggiore, y schermo minore
        let p = cam.project([2.0, 1.0, 0.0], 320, 180).unwrap();
        assert!(p.0 > 160.0 && p.1 < 90.0);
        // più vicino = più lontano dal centro schermo (prospettiva)
        let near = cam.project([2.0, 0.0, 5.0], 320, 180).unwrap();
        assert!(near.0 > p.0 && near.2 < p.2);
        // dietro la camera: None
        assert!(cam.project([0.0, 0.0, 15.0], 320, 180).is_none());
        assert!(cam.project([0.0, 0.0, 10.0], 320, 180).is_none());
        // focale lunga = FOV stretto; valori noti 24/50mm su 36mm
        let mut wide = cam; wide.focal_length_mm = 24.0;
        let mut tele = cam; tele.focal_length_mm = 50.0;
        assert!(wide.fov_y_deg(1.78) > tele.fov_y_deg(1.78));
        // sensore quadrato 36x36, 18mm: fov_y = 2*atan(1) = 90°
        let mut square = cam;
        square.focal_length_mm = 18.0;
        assert!(close(square.fov_y_deg(1.0), 90.0, 0.5),
                "fov {}", square.fov_y_deg(1.0));
    }

    #[test]
    fn parenting_inherits_translation_and_rotation() {
        let mut scene = Scene3D::new();
        let mut parent = Layer3D::null(1, "padre", [5.0, 0.0, 0.0]);
        parent.transform.rotation_deg = [0.0, 0.0, 90.0];
        let mut child = Layer3D::new(2, "figlio", 2.0, 2.0, [1.0; 4]);
        child.transform.position = [2.0, 0.0, 0.0];
        child.parent = Some(1);
        scene.layers = vec![parent, child];
        // figlio locale (2,0,0) ruotato 90° dal padre -> (0,2,0) + (5,0,0)
        let center = scene.layer_center_world(2).unwrap();
        assert!(close3(center, [5.0, 2.0, 0.0], 1e-4), "{center:?}");
        let corners = scene.layer_corners_world(2).unwrap();
        assert_eq!(corners.len(), 4);
        // genitore mancante: None, niente panic
        scene.layers[1].parent = Some(999);
        assert!(scene.world_matrix(2).is_none());
    }

    #[test]
    fn parent_cycle_does_not_loop() {
        let mut scene = Scene3D::new();
        let mut a = Layer3D::new(1, "a", 2.0, 2.0, [1.0, 0.0, 0.0, 1.0]);
        let mut b = Layer3D::new(2, "b", 2.0, 2.0, [0.0, 1.0, 0.0, 1.0]);
        a.parent = Some(2);
        b.parent = Some(1);
        scene.layers = vec![a, b];
        assert!(scene.world_matrix(1).is_none());
        assert!(scene.world_matrix(2).is_none());
        assert!(scene.depth_sorted_ids().is_empty());
        // render termina e produce il solo fondo
        let frame = scene.render(64, 36);
        assert_eq!((frame.width, frame.height), (64, 36));
        // auto-parent
        scene.layers[0].parent = Some(1);
        scene.layers[1].parent = None;
        assert!(scene.world_matrix(1).is_none());
        assert!(scene.world_matrix(2).is_some());
    }

    #[test]
    fn light_falloff_and_spot_cone() {
        let point = Light3D::point([0.0, 0.0, 5.0], [1.0; 3], 2.0, 10.0);
        let near = point.illumination([0.0, 0.0, 4.0], [0.0, 0.0, 1.0]);
        let far = point.illumination([0.0, 0.0, -5.0], [0.0, 0.0, 1.0]);
        assert!(near[0] > far[0] * 1.5, "near {near:?} far {far:?}");
        // normale opposta alla luce: buio
        let back = point.illumination([0.0, 0.0, 4.0], [0.0, 0.0, -1.0]);
        assert!(close(back[0], 0.0, 1e-6));
        // ambient: costante ovunque
        let amb = Light3D::ambient([0.5, 0.25, 1.0], 0.4);
        assert!(close3(amb.illumination([9.0, 9.0, 9.0], [1.0, 0.0, 0.0]),
                       [0.2, 0.1, 0.4], 1e-6));
        // spot verso -Z: dentro il cono luce, fuori cono zero
        let spot = Light3D::spot([0.0, 0.0, 5.0], [0.0, 0.0, -1.0],
                                 [1.0; 3], 1.0, 0.0, 20.0);
        let inside = spot.illumination([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let outside = spot.illumination([4.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert!(inside[0] > 0.9, "{inside:?}");
        assert!(close(outside[0], 0.0, 1e-6), "{outside:?}");
        // scena con solo ambient+spot: fuori cono resta solo ambient
        let mut scene = Scene3D::new();
        scene.lights = vec![amb, spot];
        let total = scene.total_illumination([4.0, 0.0, 0.0],
                                             [0.0, 0.0, 1.0]);
        assert!(close3(total, [0.2, 0.1, 0.4], 1e-5));
    }

    #[test]
    fn depth_sort_far_to_near() {
        let mut scene = Scene3D::new();
        let mk = |id: u64, z: f32| {
            let mut l = Layer3D::new(id, "l", 1.0, 1.0, [1.0; 4]);
            l.transform.position = [0.0, 0.0, z];
            l
        };
        scene.layers = vec![mk(1, 2.0), mk(2, -4.0), mk(3, 0.0)];
        assert_eq!(scene.depth_sorted_ids(), vec![2, 3, 1]);
    }

    #[test]
    fn demo_render_nonempty_with_extrusion_and_title() {
        let scene = demo_scene3d();
        let frame = scene.render(320, 180);
        assert_eq!((frame.width, frame.height), (320, 180));
        // forma rossa presente in quantità
        let red = frame.pixels.iter()
            .filter(|p| p[0] > 0.35 && p[0] > p[1] * 1.6).count();
        assert!(red > 400, "pixel rossi {red}");
        // barra bianca + testo titolo: pixel chiari presenti
        let bright = frame.pixels.iter()
            .filter(|p| p[0] > 0.75 && p[1] > 0.75 && p[2] > 0.75).count();
        assert!(bright > 100, "pixel chiari {bright}");
        // varietà cromatica: non è un frame piatto
        let mut buckets = [false; 64];
        for p in &frame.pixels {
            let idx = ((p[0] * 3.99) as usize) * 16
                + ((p[1] * 3.99) as usize) * 4
                + ((p[2] * 3.99) as usize);
            buckets[idx.min(63)] = true;
        }
        assert!(buckets.iter().filter(|b| **b).count() >= 8);
    }

    #[test]
    fn near_layer_covers_far_layer() {
        let mut scene = Scene3D::new();
        scene.background = [0.0, 0.0, 0.0, 1.0];
        scene.lights = vec![Light3D::ambient([1.0; 3], 1.0)];
        let mut far = Layer3D::new(1, "lontano", 8.0, 5.0,
                                   [1.0, 0.0, 0.0, 1.0]);
        far.transform.position = [0.0, 0.0, -2.0];
        let mut near = Layer3D::new(2, "vicino", 3.0, 3.0,
                                    [0.0, 1.0, 0.0, 1.0]);
        near.transform.position = [0.0, 0.0, 2.0];
        scene.layers = vec![far, near];
        let frame = scene.render(160, 90);
        let center = frame.get(80, 45);
        assert!(center[1] > 0.9 && center[0] < 0.1,
                "centro deve essere il layer vicino verde: {center:?}");
        // angolo: solo fondo/lontano, non verde
        assert!(frame.get(2, 2)[1] < 0.1);
    }

    #[test]
    fn extrusion_adds_side_pixels() {
        let build = |depth: f32| {
            let mut scene = Scene3D::new();
            scene.background = [0.0, 0.0, 0.0, 1.0];
            scene.lights = vec![Light3D::ambient([1.0; 3], 1.0)];
            let mut layer = Layer3D::new(1, "box", 3.0, 3.0,
                                         [0.9, 0.3, 0.2, 1.0]);
            layer.transform.rotation_deg = [10.0, -35.0, 0.0];
            layer.extrude_depth = depth;
            scene.layers = vec![layer];
            scene.render(200, 120)
        };
        let flat = build(0.0);
        let extruded = build(1.6);
        let count = |img: &RgbaImage| img.pixels.iter()
            .filter(|p| p[0] > 0.15).count();
        assert!(count(&extruded) > count(&flat) + 150,
                "estruso {} vs piatto {}", count(&extruded), count(&flat));
        // i lati sono più scuri della faccia (fattore 0.55)
        let dark_side = extruded.pixels.iter()
            .filter(|p| p[0] > 0.25 && p[0] < 0.65 && p[0] > p[1] * 1.8)
            .count();
        assert!(dark_side > 100, "pixel laterali scuri {dark_side}");
    }

    #[test]
    fn motion_blur_averages_samples() {
        let mut scene = Scene3D::new();
        scene.background = [0.0, 0.0, 0.0, 1.0];
        scene.lights = vec![Light3D::ambient([1.0; 3], 1.0)];
        scene.shutter_angle_deg = 360.0;
        let mut layer = Layer3D::new(1, "veloce", 1.6, 1.6,
                                     [1.0, 1.0, 1.0, 1.0]);
        layer.transform.position = [0.0, 0.0, 0.0];
        scene.layers = vec![layer];
        let still = scene.render(200, 100);
        // velocità 12 unità/s, dt 1/24, shutter pieno: corsa 0.5 unità
        let blurred = scene.render_with_motion_blur(
            200, 100, 8, 1.0 / 24.0, |_| [12.0, 0.0, 0.0]);
        let lit = |img: &RgbaImage| img.pixels.iter()
            .filter(|p| p[0] > 0.05).count();
        // la scia allarga l'impronta orizzontale
        assert!(lit(&blurred) > lit(&still),
                "blur {} vs fermo {}", lit(&blurred), lit(&still));
        // pixel di scia: valore intermedio, non 0 né 1 pieno
        assert!(blurred.pixels.iter()
            .any(|p| p[0] > 0.08 && p[0] < 0.85));
        // samples=1 o shutter 0: identico al render fermo
        let one = scene.render_with_motion_blur(
            200, 100, 1, 1.0 / 24.0, |_| [12.0, 0.0, 0.0]);
        assert_eq!(one.pixels, still.pixels);
    }

    #[test]
    fn shadow_darkens_receiver_and_dof_blurs_out_of_focus() {
        // ombra: ricevente con/senza caster davanti
        let build = |cast: bool| {
            let mut scene = Scene3D::new();
            scene.background = [0.0, 0.0, 0.0, 1.0];
            scene.lights = vec![Light3D::ambient([1.0; 3], 1.0)];
            let mut back = Layer3D::new(1, "fondo", 9.0, 5.0,
                                        [0.8, 0.8, 0.8, 1.0]);
            back.transform.position = [0.0, 0.0, -2.0];
            back.receive_shadow = true;
            let mut front = Layer3D::new(2, "caster", 2.0, 2.0,
                                         [0.9, 0.2, 0.2, 1.0]);
            front.transform.position = [-0.5, 0.3, 1.0];
            front.cast_shadow = cast;
            scene.layers = vec![back, front];
            scene.render(200, 120)
        };
        let with = build(true);
        let without = build(false);
        // area in basso a destra del caster: ombra => più scura
        let darkened = with.pixels.iter().zip(without.pixels.iter())
            .filter(|(a, b)| a[0] < b[0] - 0.08 && b[0] > 0.6).count();
        assert!(darkened > 80, "pixel in ombra {darkened}");

        // DOF: layer lontano dal fuoco con apertura larga = bordi morbidi
        let mut scene = Scene3D::new();
        scene.background = [0.0, 0.0, 0.0, 1.0];
        scene.lights = vec![Light3D::ambient([1.0; 3], 1.0)];
        scene.camera.aperture = 1.4;
        scene.camera.focus_distance = 10.0;
        let mut layer = Layer3D::new(1, "fuori fuoco", 3.0, 3.0,
                                     [1.0, 1.0, 1.0, 1.0]);
        layer.transform.position = [0.0, 0.0, -8.0]; // depth 18 vs fuoco 10
        scene.layers = vec![layer];
        assert!(scene.dof_sigma(1) > 0.35);
        let frame = scene.render(160, 90);
        // esistono pixel di transizione grigi (bordo sfocato)
        let gray = frame.pixels.iter()
            .filter(|p| p[0] > 0.08 && p[0] < 0.85).count();
        assert!(gray > 40, "pixel di bordo DOF {gray}");
        // a fuoco: sigma ~0
        scene.layers[0].transform.position = [0.0, 0.0, 0.0];
        assert!(scene.dof_sigma(1) < 0.35);
    }
}
