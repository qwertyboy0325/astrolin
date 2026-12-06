//! Camera colour: turning the sensor's native RGB into linear sRGB / Rec.709 primaries.

/// Linear sRGB (D65) to CIE XYZ.
const SRGB_TO_XYZ: [f64; 9] = [0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522, 0.0721750, 0.0193339, 0.1191920, 0.9503041];

fn mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    std::array::from_fn(|i| (0..3).map(|k| a[(i / 3) * 3 + k] * b[k * 3 + i % 3]).sum())
}

fn invert(m: &[f64; 9]) -> Option<[f64; 9]> {
    let c = [
        m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
        m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
        m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3],
    ];
    let det = m[0] * c[0] + m[1] * c[3] + m[2] * c[6];
    (det.abs() > 1e-12).then(|| c.map(|v| v / det))
}

/// From a camera's XYZ-to-camera matrix (D65, as published in DNG / raw converters),
/// derive the matrix that takes **white-balanced** camera RGB to linear sRGB.
///
/// The sRGB-to-camera matrix has its rows scaled to sum to 1 before inversion, so a
/// neutral (equal R, G, B) camera pixel stays neutral: white balance is not disturbed.
pub fn camera_to_srgb(xyz_to_camera: &[f32; 9]) -> Option<[f32; 9]> {
    let mut srgb_to_cam = mul(&xyz_to_camera.map(f64::from), &SRGB_TO_XYZ);
    for row in srgb_to_cam.chunks_mut(3) {
        let sum: f64 = row.iter().sum();
        if sum.abs() < 1e-9 {
            return None;
        }
        row.iter_mut().for_each(|v| *v /= sum);
    }
    invert(&srgb_to_cam).map(|m| m.map(|v| v as f32))
}

/// Apply a row-major 3x3 matrix to an RGB triple.
#[inline]
pub fn apply(m: &[f32; 9], p: [f32; 3]) -> [f32; 3] {
    [m[0] * p[0] + m[1] * p[1] + m[2] * p[2], m[3] * p[0] + m[4] * p[1] + m[5] * p[2], m[6] * p[0] + m[7] * p[1] + m[8] * p[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nikon Z 8, D65.
    const Z8: [f32; 9] = [1.1423, -0.4564, -0.1123, -0.4816, 1.2895, 0.2119, -0.021, 0.1061, 0.7282];

    #[test]
    fn neutral_stays_neutral_and_colours_gain_saturation() {
        let m = camera_to_srgb(&Z8).unwrap();
        let grey = apply(&m, [0.4, 0.4, 0.4]);
        assert!(grey.iter().all(|v| (v - 0.4).abs() < 1e-5), "{grey:?}");
        // Camera primaries overlap, so undoing that must push colours apart:
        // strong diagonal, negative off-diagonal terms overall.
        for i in 0..3 {
            assert!(m[i * 4] > 1.2, "{m:?}");
        }
        let red = apply(&m, [1.0, 0.5, 0.5]);
        assert!(red[0] - red[1] > 0.5 + 0.1, "saturation should increase: {red:?}");
    }

    #[test]
    fn identity_camera_reproduces_srgb() {
        // A sensor whose response is exactly XYZ->sRGB needs no correction.
        let xyz_to_srgb = invert(&SRGB_TO_XYZ).unwrap().map(|v| v as f32);
        let m = camera_to_srgb(&xyz_to_srgb).unwrap();
        for (i, v) in m.iter().enumerate() {
            assert!((v - if i % 4 == 0 { 1.0 } else { 0.0 }).abs() < 1e-4, "{m:?}");
        }
        assert!(camera_to_srgb(&[0.0; 9]).is_none());
    }
}
