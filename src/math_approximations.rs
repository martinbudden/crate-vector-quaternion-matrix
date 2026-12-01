#![allow(unused)]
#![allow(clippy::inline_always)]
#![allow(clippy::excessive_precision)]

use core::ops::Neg;
use num_traits::{Num, float::FloatCore};
// see [Optimized Trigonometric Functions on TI Arm Cores](https://www.ti.com/lit/an/sprad27a/sprad27a.pdf)
// for explanation of range mapping and coefficients

// For sin and cos functions r (remainder) is in range [-0.5, 0.5] and pre-scaled by 2/PI.

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
impl super::MathMethods for f32 {
    fn sin_cos(self) -> (Self, Self) {
        sin_cos_approx_f32(self)
    }
    fn sin(self) -> Self {
        sin_approx_f32(self)
    }
    fn cos(self) -> Self {
        cos_approx_f32(self)
    }
    fn tan(self) -> Self {
        tan_approx_f32(self)
    }
    fn asin(self) -> Self {
        asin_approx_f32(self)
    }
    fn acos(self) -> Self {
        acos_approx_f32(self)
    }
    // note: atan2(x, y) = x.atan2(y)
    fn atan2(self, y: Self) -> Self {
        atan2_approx_f32(self, y)
    }
    fn atan(self) -> Self {
        atan2_approx_f32(self, 1.0)
    }
    fn sqrt(self) -> Self {
        super::sqrt_approximations::sqrt_f32(self)
    }
    fn sqrt_reciprocal(self) -> Self {
        super::sqrt_approximations::sqrt_reciprocal_f32(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        exp_approx_f32(self)
    }
    #[inline(always)]
    fn exp2(self) -> Self {
        exp2_approx_f32(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        ln_approx_f32(self)
    }
    #[inline(always)]
    fn log2(self) -> Self {
        log2_approx_f32(self)
    }
    #[inline(always)]
    fn log10(self) -> Self {
        log10_approx_f32(self)
    }
    #[inline(always)]
    fn log(self, base: Self) -> Self {
        log_approx_f32(self, base)
    }
    #[inline(always)]
    fn powf(self, e: Self) -> Self {
        powf_approx_f32(self, e)
    }
}

#[cfg(all(not(feature = "std"), not(feature = "libm")))]
impl super::MathMethods for f64 {
    fn sin_cos(self) -> (Self, Self) {
        sin_cos_approx_f64(self)
    }
    fn sin(self) -> Self {
        sin_approx_f64(self)
    }
    fn cos(self) -> Self {
        cos_approx_f64(self)
    }
    fn tan(self) -> Self {
        tan_approx_f64(self)
    }
    fn asin(self) -> Self {
        asin_approx_f64(self)
    }
    fn acos(self) -> Self {
        acos_approx_f64(self)
    }
    // note: atan2(x, y) = x.atan2(y)
    fn atan2(self, y: Self) -> Self {
        atan2_approx_f64(self, y)
    }
    fn atan(self) -> Self {
        atan2_approx_f64(self, 1.0)
    }
    fn sqrt(self) -> Self {
        super::sqrt_approximations::sqrt_f64(self)
    }
    fn sqrt_reciprocal(self) -> Self {
        super::sqrt_approximations::sqrt_reciprocal_f64(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        exp_approx_f64(self)
    }
    #[inline(always)]
    fn exp2(self) -> Self {
        exp2_approx_f64(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        ln_approx_f64(self)
    }
    #[inline(always)]
    fn log2(self) -> Self {
        log2_approx_f64(self)
    }
    #[inline(always)]
    fn log10(self) -> Self {
        log10_approx_f64(self)
    }
    #[inline(always)]
    fn log(self, base: Self) -> Self {
        log_approx_f64(self, base)
    }
    #[inline(always)]
    fn powf(self, e: Self) -> Self {
        powf_approx_f64(self, e)
    }
}

trait Sin5Coefficients {
    const SIN_C1: Self;
    const SIN_C3: Self;
    const SIN_C5: Self;
}

trait Cos6Coefficients {
    const COS_C0: Self;
    const COS_C2: Self;
    const COS_C4: Self;
    const COS_C6: Self;
}

trait ATan7Coefficients {
    const ATAN_C1: Self;
    const ATAN_C3: Self;
    const ATAN_C5: Self;
    const ATAN_C7: Self;
}

trait ATan9Coefficients {
    const ATAN_C1: Self;
    const ATAN_C3: Self;
    const ATAN_C5: Self;
    const ATAN_C7: Self;
    const ATAN_C9: Self;
}

trait ATan11Coefficients {
    const ATAN_C1: Self;
    const ATAN_C3: Self;
    const ATAN_C5: Self;
    const ATAN_C7: Self;
    const ATAN_C9: Self;
    const ATAN_C11: Self;
}

trait Exp6Coefficients {
    const EXP_C0: Self;
    const EXP_C1: Self;
    const EXP_C2: Self;
    const EXP_C3: Self;
    const EXP_C4: Self;
    const EXP_C5: Self;
    const EXP_C6: Self;
}

trait Exp7Coefficients {
    const EXP_C0: Self;
    const EXP_C1: Self;
    const EXP_C2: Self;
    const EXP_C3: Self;
    const EXP_C4: Self;
    const EXP_C5: Self;
    const EXP_C6: Self;
    const EXP_C7: Self;
}

trait Ln7Coefficients {
    const LN_C1: Self;
    const LN_C3: Self;
    const LN_C5: Self;
    const LN_C7: Self;
}

// sin4 (5.60E-07): x * (0.9999949932098388671875 + x2*(-0.166601598262786865234375 + x2*8.12153331935405731201171875e-3))
// sin5 (1.80E-09): x * (1 + x2*(-0.166666507720947265625 +x2*(8.331983350217342376708984375e-3 + x2*(-1.94961365195922553539276123046875e-4))))
// cos4 (6.70E-06): 0.999990046024322509765625 + x2*(-0.4997082054615020751953125 + x2*4.03986163437366485595703125e-2))
// cos5 (6.00E-08): 0.999999940395355224609375 + x2*(-0.499998986721038818359375 + x2*(4.1663490235805511474609375e-2 + x2*(-1.385320327244699001312255859375e-3 + x2*2.31450176215730607509613037109375e-5)))
// tan4 (8.00E-05): x * (0.99921381473541259765625 + x2 * (-0.321175038814544677734375 + x2 * (0.146264731884002685546875 + x2 * (-3.8986742496490478515625e-2))))
// tan4 (2.30E-05): x * (0.999970018863677978515625 + x2 * (-0.3317006528377532958984375 + x2 * (0.1852150261402130126953125 + x2 * (-9.1925732791423797607421875e-2 + x2 * 2.386303804814815521240234375e-2))))

impl Sin5Coefficients for f32 {
    const SIN_C1: Self = core::f32::consts::FRAC_PI_2;
    const SIN_C3: Self = -0.645_685_195_92;
    const SIN_C5: Self = 0.077_562_883_496;
}

impl Sin5Coefficients for f64 {
    const SIN_C1: Self = core::f64::consts::FRAC_PI_2;
    const SIN_C3: Self = -0.645_685_195_92;
    const SIN_C5: Self = 0.077_562_883_496;
}

impl Cos6Coefficients for f32 {
    const COS_C0: Self = 1.0;
    const COS_C2: Self = -1.233_697_652_82;
    const COS_C4: Self = 0.253_601_074_22;
    const COS_C6: Self = -0.020_408_373_326;
}

impl Cos6Coefficients for f64 {
    const COS_C0: Self = 1.0;
    const COS_C2: Self = -1.233_697_652_82;
    const COS_C4: Self = 0.253_601_074_22;
    const COS_C6: Self = -0.020_408_373_326;
}

impl ATan7Coefficients for f32 {
    const ATAN_C1: Self = 0.999_213_814_735_412_597_656_25;
    const ATAN_C3: Self = -0.321_175_038_814_544_677_734_375;
    const ATAN_C5: Self = 0.146_264_731_884_002_685_546_875;
    const ATAN_C7: Self = -3.898_674_249_649_047_851_562_5e-2;
}

impl ATan7Coefficients for f64 {
    const ATAN_C1: Self = 0.999_213_814_735_412_597_656_25;
    const ATAN_C3: Self = -0.321_175_038_814_544_677_734_375;
    const ATAN_C5: Self = 0.146_264_731_884_002_685_546_875;
    const ATAN_C7: Self = -3.898_674_249_649_047_851_562_5e-2;
}

impl ATan9Coefficients for f32 {
    const ATAN_C1: Self = 0.999_970_018_863_677_978_515_625;
    const ATAN_C3: Self = -0.331_700_652_837_753_295_898_437_5;
    const ATAN_C5: Self = 0.185_215_026_140_213_012_695_312_5;
    const ATAN_C7: Self = -9.192_573_279_142_379_760_742_187_5e-2;
    const ATAN_C9: Self = 2.386_303_804_814_815_521_240_234_375e-2;
}

impl ATan9Coefficients for f64 {
    const ATAN_C1: Self = 0.999_970_018_863_677_978_515_625;
    const ATAN_C3: Self = -0.331_700_652_837_753_295_898_437_5;
    const ATAN_C5: Self = 0.185_215_026_140_213_012_695_312_5;
    const ATAN_C7: Self = -9.192_573_279_142_379_760_742_187_5e-2;
    const ATAN_C9: Self = 2.386_303_804_814_815_521_240_234_375e-2;
}

impl ATan11Coefficients for f32 {
    const ATAN_C1: Self = 0.999_995_648_860_931_396_484_375;
    const ATAN_C3: Self = -0.332_994_967_699_050_903_320_312_5;
    const ATAN_C5: Self = 0.195_637_956_261_634_826_660_156_25;
    const ATAN_C7: Self = -0.121_243_648_231_029_510_498_046_875;
    const ATAN_C9: Self = 5.748_184_770_345_687_866_210_937_5e-2;
    const ATAN_C11: Self = -1.348_210_778_087_377_548_217_773_437_5e-2;
}

impl ATan11Coefficients for f64 {
    const ATAN_C1: Self = 0.999_995_648_860_931_396_484_375;
    const ATAN_C3: Self = -0.332_994_967_699_050_903_320_312_5;
    const ATAN_C5: Self = 0.195_637_956_261_634_826_660_156_25;
    const ATAN_C7: Self = -0.121_243_648_231_029_510_498_046_875;
    const ATAN_C9: Self = 5.748_184_770_345_687_866_210_937_5e-2;
    const ATAN_C11: Self = -1.348_210_778_087_377_548_217_773_437_5e-2;
}

impl Exp6Coefficients for f32 {
    const EXP_C0: Self = 1.0;
    const EXP_C1: Self = 1.0;
    const EXP_C2: Self = 0.5; // 1/2
    const EXP_C3: Self = 0.166_666_666_666_666_667; // 1/6
    const EXP_C4: Self = 4.166_666_666_666_666_667e-2; // 1/24
    const EXP_C5: Self = 8.333_333_333_333_333_333e-3; // 1/120
    const EXP_C6: Self = 1.388_888_888_888_888_889e-3; // 1/720
}

impl Exp6Coefficients for f64 {
    const EXP_C0: Self = 1.0;
    const EXP_C1: Self = 1.0;
    const EXP_C2: Self = 0.5; // 1/2
    const EXP_C3: Self = 0.166_666_666_666_666_667; // 1/6
    const EXP_C4: Self = 4.166_666_666_666_666_667e-2; // 1/24
    const EXP_C5: Self = 8.333_333_333_333_333_333e-3; // 1/120
    const EXP_C6: Self = 1.388_888_888_888_888_889e-3; // 1/720
}

impl Exp7Coefficients for f32 {
    const EXP_C0: Self = 1.0;
    const EXP_C1: Self = 1.0;
    const EXP_C2: Self = 0.5; // 1/2
    const EXP_C3: Self = 0.166_666_666_666_666_667; // 1/6
    const EXP_C4: Self = 4.166_666_666_666_666_667e-2; // 1/24
    const EXP_C5: Self = 8.333_333_333_333_333_333e-3; // 1/120
    const EXP_C6: Self = 1.388_888_888_888_888_889e-3; // 1/720
    const EXP_C7: Self = 1.984_126_984_126_984_127e-4; // 1/5040
}

impl Exp7Coefficients for f64 {
    const EXP_C0: Self = 1.0;
    const EXP_C1: Self = 1.0;
    const EXP_C2: Self = 0.5; // 1/2
    const EXP_C3: Self = 0.166_666_666_666_666_666_666_666_666_666_666_7; // 1/6
    const EXP_C4: Self = 0.041_666_666_666_666_666_666_666_666_666_666_67; // 1/24
    const EXP_C5: Self = 0.008_333_333_333_333_333_333_333_333_333_333_333; // 1/120
    const EXP_C6: Self = 0.001_388_888_888_888_888_888_888_888_888_888_889; // 1/720
    const EXP_C7: Self = 0.000_198_412_698_412_698_412_698_412_698_412_698_4; // 1/5040
}

impl Ln7Coefficients for f32 {
    const LN_C1: Self = 2.0;
    const LN_C3: Self = 2.0 / 3.0;
    const LN_C5: Self = 2.0 / 5.0;
    const LN_C7: Self = 2.0 / 7.0;
}

impl Ln7Coefficients for f64 {
    const LN_C1: Self = 2.0;
    const LN_C3: Self = 2.0 / 3.0;
    const LN_C5: Self = 2.0 / 5.0;
    const LN_C7: Self = 2.0 / 7.0;
}

#[inline(always)]
fn sin_poly5<T>(r: T) -> T
where
    T: Copy + Num + Sin5Coefficients,
{
    let r2 = r * r;
    r * (T::SIN_C1 + r2 * (T::SIN_C3 + r2 * T::SIN_C5))
}

#[inline(always)]
fn cos_poly6<T>(r: T) -> T
where
    T: Copy + Num + Cos6Coefficients,
{
    let r2 = r * r;
    T::COS_C0 + r2 * (T::COS_C2 + r2 * (T::COS_C4 + r2 * T::COS_C6))
}

#[inline(always)]
fn atan_poly7<T>(r: T) -> T
where
    T: Copy + Num + ATan7Coefficients,
{
    let r2 = r * r;
    r * (T::ATAN_C1 + r2 * (T::ATAN_C3 + r2 * (T::ATAN_C5 + r2 * T::ATAN_C7)))
}

#[inline(always)]
fn atan_poly9<T>(r: T) -> T
where
    T: Copy + Num + ATan9Coefficients,
{
    let r2 = r * r;
    r * (T::ATAN_C1 + r2 * (T::ATAN_C3 + r2 * (T::ATAN_C5 + r2 * (T::ATAN_C7 + r2 * T::ATAN_C9))))
}

#[inline(always)]
fn atan_poly11<T>(r: T) -> T
where
    T: Copy + Num + ATan11Coefficients,
{
    let r2 = r * r;
    r * (T::ATAN_C1 + r2 * (T::ATAN_C3 + r2 * (T::ATAN_C5 + r2 * (T::ATAN_C7 + r2 * (T::ATAN_C9 + r2 * T::ATAN_C11)))))
}

#[inline(always)]
fn exp_poly6<T>(r: T) -> T
where
    T: Copy + Num + Exp6Coefficients,
{
    // e^r = 1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5! + r^6/6!
    T::EXP_C0 + r * (T::EXP_C1 + r * (T::EXP_C2 + r * (T::EXP_C3 + r * (T::EXP_C4 + r * (T::EXP_C5 + r * T::EXP_C6)))))
}

#[inline(always)]
fn exp_poly7<T>(r: T) -> T
where
    T: Copy + Num + Exp7Coefficients,
{
    // e^r = 1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5! + r^6/6! + r^7/7!
    T::EXP_C0
        + r * (T::EXP_C1
            + r * (T::EXP_C2 + r * (T::EXP_C3 + r * (T::EXP_C4 + r * (T::EXP_C5 + r * (T::EXP_C6 + r * T::EXP_C7))))))
}

#[inline(always)]
fn ln_poly5<T>(r: T) -> T
where
    T: Copy + Num + Ln7Coefficients,
{
    let r2 = r * r;
    r * (T::LN_C1 + r2 * (T::LN_C3 + r2 * T::LN_C5))
}

#[inline(always)]
fn ln_poly7<T>(r: T) -> T
where
    T: Copy + Num + Ln7Coefficients,
{
    let r2 = r * r;
    r * (T::LN_C1 + r2 * (T::LN_C3 + r2 * (T::LN_C5 + r2 * T::LN_C7)))
}

// For sin/cos quadrant helper functions:
// 2 least significant bits of q are quadrant index, ie [0, 1, 2, 3].
#[inline]
fn sin_quadrant<T>(r: T, q: i32) -> T
where
    T: Copy + Num + Neg<Output = T> + Sin5Coefficients + Cos6Coefficients,
{
    if q & 1 == 0 {
        // even quadrant: use sin
        let sin = sin_poly5::<T>(r);
        return if q & 2 == 0 { sin } else { -sin };
    }
    // odd quadrant: use cos
    let cos = cos_poly6::<T>(r);
    if q & 2 == 0 { cos } else { -cos }
}

#[inline]
fn cos_quadrant<T>(r: T, q: i32) -> T
where
    T: Copy + Num + Neg<Output = T> + Sin5Coefficients + Cos6Coefficients,
{
    if q & 1 == 0 {
        // even quadrant: use cos
        let cos = cos_poly6::<T>(r);
        return if q & 2 == 0 { cos } else { -cos };
    }
    // odd quadrant: use sin
    let sin = sin_poly5::<T>(r);
    if q & 2 == 0 { -sin } else { sin }
}

#[inline]
fn sin_cos_quadrant<T>(r: T, q: i32) -> (T, T)
where
    T: Copy + Num + Neg<Output = T> + Sin5Coefficients + Cos6Coefficients,
{
    let sin = sin_poly5::<T>(r);
    let cos = cos_poly6::<T>(r);

    // map values according to quadrant
    let sin_cos = if q & 1 == 0 { (sin, cos) } else { (cos, -sin) };

    if q & 2 == 0 { sin_cos } else { (-sin_cos.0, -sin_cos.1) }
}

/// Approximates `sin(x)` using Padé approximant and quadrant reduction.
///
/// # Accuracy
///
/// The approximation is designed for finite inputs whose range reduction
/// remains sufficiently accurate for the underlying floating-point type.
///
/// # Saturation
///
/// The input is not clamped or saturated.
/// Absolute values of `x` greater than `1_000_000.0` will produce inaccurate results.
///
/// Infinite inputs produce NaN through the range-reduction calculation. NaN inputs propagate as NaN.
#[inline(always)]
#[must_use]
pub fn sin_approx_f32(x: f32) -> f32 {
    let t = x * core::f32::consts::FRAC_2_PI; // so remainder will be scaled from range [-PI/4, PI/4] ([-45, 45] degrees) to [-0.5, 0.5]
    let q = FloatCore::round(t); // nearest quadrant
    let r = t - q;
    debug_assert!(r.is_finite() && (-0.5..=0.5).contains(&r), "sin range reduction failed");
    #[allow(clippy::cast_possible_truncation)]
    sin_quadrant(r, q as i32)
}

/// Approximates `sin(x)` using Padé approximant and quadrant reduction.
///
/// # Accuracy
///
/// The approximation is designed for finite inputs whose range reduction
/// remains sufficiently accurate for the underlying floating-point type.
///
/// # Saturation
///
/// The input is not clamped or saturated.
/// Absolute values of `x` greater than `1_000_000_000_000.0` will produce inaccurate results.
///
/// Infinite inputs produce NaN through the range-reduction calculation. NaN inputs propagate as NaN.
#[inline(always)]
#[must_use]
pub fn sin_approx_f64(x: f64) -> f64 {
    let t = x * core::f64::consts::FRAC_2_PI; // so remainder will be scaled from range [-PI/4, PI/4] ([-45, 45] degrees) to [-0.5, 0.5]
    let q = FloatCore::round(t); // nearest quadrant
    let r = t - q;
    debug_assert!(r.is_finite() && (-0.5..=0.5).contains(&r), "sin range reduction failed");
    #[allow(clippy::cast_possible_truncation)]
    sin_quadrant(r, q as i32)
}

/// Approximates `cos(x)` using Padé approximant and quadrant reduction.
///
/// # Accuracy
///
/// The approximation is designed for finite inputs whose range reduction
/// remains sufficiently accurate for the underlying floating-point type.
///
/// # Saturation
///
/// The input is not clamped or saturated.
/// Absolute values of `x` greater than `1_000_000.0` will produce inaccurate results.
///
/// Infinite inputs produce NaN through the range-reduction calculation. NaN inputs propagate as NaN.
#[inline(always)]
#[must_use]
pub fn cos_approx_f32(x: f32) -> f32 {
    let t = x * core::f32::consts::FRAC_2_PI; // so remainder will be scaled from range [-PI/4, PI/4] ([-45, 45] degrees) to [-0.5, 0.5]
    let q = FloatCore::round(t); // nearest quadrant
    let r = t - q; // remainder in range [-0.5, 0.5]
    debug_assert!(r.is_finite() && (-0.5..=0.5).contains(&r), "cos range reduction failed");
    #[allow(clippy::cast_possible_truncation)]
    cos_quadrant(r, q as i32)
}

/// Approximates `cos(x)` using Padé approximant and quadrant reduction.
///
/// # Accuracy
///
/// The approximation is designed for finite inputs whose range reduction
/// remains sufficiently accurate for the underlying floating-point type.
///
/// # Saturation
///
/// The input is not clamped or saturated.
/// Absolute values of `x` greater than `1_000_000_000_000.0` will produce inaccurate results.
///
/// Infinite inputs produce NaN through the range-reduction calculation. NaN inputs propagate as NaN.
#[inline(always)]
#[must_use]
pub fn cos_approx_f64(x: f64) -> f64 {
    let t = x * core::f64::consts::FRAC_2_PI; // so remainder will be scaled from range [-PI/4, PI/4] ([-45, 45] degrees) to [-0.5, 0.5]
    let q = FloatCore::round(t); // nearest quadrant
    let r = t - q; // remainder in range [-0.5, 0.5]
    debug_assert!(r.is_finite() && (-0.5..=0.5).contains(&r), "cos range reduction failed");
    #[allow(clippy::cast_possible_truncation)]
    cos_quadrant(r, q as i32)
}

/// `sin_cos(x)` calculated using Padé approximants.
#[inline(always)]
#[must_use]
pub fn sin_cos_approx_f32(x: f32) -> (f32, f32) {
    let t = x * core::f32::consts::FRAC_2_PI; // so remainder will be scaled from range [-PI/4, PI/4] ([-45, 45] degrees) to [-0.5, 0.5]
    let q = FloatCore::round(t); // nearest quadrant
    let r = t - q; // remainder in range [-0.5, 0.5]
    debug_assert!(r.is_finite() && (-0.5..=0.5).contains(&r), "sin_cos range reduction failed");
    #[allow(clippy::cast_possible_truncation)]
    sin_cos_quadrant(r, q as i32)
}

/// `sin_cos(x)` calculated using Padé approximants.
#[inline(always)]
#[must_use]
pub fn sin_cos_approx_f64(x: f64) -> (f64, f64) {
    let t = x * core::f64::consts::FRAC_2_PI; // so remainder will be scaled from range [-PI/4, PI/4] ([-45, 45] degrees) to [-0.5, 0.5]
    let q = FloatCore::round(t); // nearest quadrant
    let r = t - q; // remainder in range [-0.5, 0.5]
    debug_assert!(r.is_finite() && (-0.5..=0.5).contains(&r), "sin_cos range reduction failed");
    #[allow(clippy::cast_possible_truncation)]
    sin_cos_quadrant(r, q as i32)
}

#[inline(always)]
#[must_use]
fn tan_approx_f32(x: f32) -> f32 {
    let (sin, cos) = sin_cos_approx_f32(x);
    sin / cos
}

#[inline(always)]
#[must_use]
fn tan_approx_f64(x: f64) -> f64 {
    let (sin, cos) = sin_cos_approx_f64(x);
    sin / cos
}

/// Arctangent of y/x (f32).
#[inline(always)]
#[must_use]
pub fn atan2_approx_f32(y: f32, x: f32) -> f32 {
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }

    let abs_y = y.abs();
    let abs_x = x.abs();

    // Octant reduction
    let (ratio, offset, sign) = if abs_y > abs_x {
        // Octant 2: FRAC_PI_2 - atan(x/y)
        (abs_x / abs_y, core::f32::consts::FRAC_PI_2, -1.0)
    } else {
        // Octant 1: 0.0 + atan(y/x)
        (abs_y / abs_x, 0.0, 1.0)
    };

    // Calculate core first-quadrant angle cleanly
    let mut angle = offset + (sign * atan_poly9(ratio));

    // Map back to the correct quadrant based on original signs
    if x < 0.0 {
        angle = core::f32::consts::PI - angle;
    }
    if y < 0.0 {
        angle = -angle;
    }

    angle
}

#[inline(always)]
#[must_use]
fn atan2_approx_f64(y: f64, x: f64) -> f64 {
    #[allow(clippy::cast_possible_truncation)]
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }

    let abs_y = y.abs();
    let abs_x = x.abs();

    // Octant reduction
    let (ratio, offset, sign) = if abs_y > abs_x {
        // Octant 2: FRAC_PI_2 - atan(x/y)
        (abs_x / abs_y, core::f64::consts::FRAC_PI_2, -1.0)
    } else {
        // Octant 1: 0.0 + atan(y/x)
        (abs_y / abs_x, 0.0, 1.0)
    };

    // Calculate core first-quadrant angle cleanly
    let mut angle = offset + (sign * atan_poly9(ratio));

    // Map back to the correct quadrant based on original signs
    if x < 0.0 {
        angle = core::f64::consts::PI - angle;
    }
    if y < 0.0 {
        angle = -angle;
    }

    angle
}

#[inline(always)]
#[must_use]
fn asin_approx_f32(x: f32) -> f32 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f32::NAN;
    }
    atan2_approx_f32(x, super::sqrt_approximations::sqrt_f32(1.0 - x * x))
}

#[inline(always)]
#[must_use]
fn asin_approx_f64(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    atan2_approx_f64(x, super::sqrt_approximations::sqrt_f64(1.0 - x * x))
}

#[inline(always)]
#[must_use]
fn acos_approx_f32(x: f32) -> f32 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f32::NAN;
    }
    atan2_approx_f32(super::sqrt_approximations::sqrt_f32(1.0 - x * x), x)
}

#[inline(always)]
#[must_use]
fn acos_approx_f64(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    atan2_approx_f64(super::sqrt_approximations::sqrt_f64(1.0 - x * x), x)
}

/// Approximates e^x for f32 using range reduction and a Taylor series.
#[inline(always)]
#[must_use]
fn exp_approx_f32(x: f32) -> f32 {
    const LN_2: f32 = core::f32::consts::LN_2;
    const FRAC_1_LN_2: f32 = 1.0 / LN_2;
    const EXP_MIN: f32 = -103.972_08; // allows subnormal values
    const EXP_MAX: f32 = 88.722_839;

    if x.is_nan() {
        return f32::NAN;
    }
    if x > EXP_MAX {
        return f32::INFINITY;
    }
    if x < EXP_MIN {
        return 0.0;
    }

    // Argument reduction: x = k * ln(2) + r
    // We round to the nearest integer to keep the remainder 'r' as small as possible (-0.35 <= r <= 0.35)
    let k = (x * FRAC_1_LN_2).round();
    let r = x - k * LN_2;

    let exp = exp_poly7(r);

    // Correctly scale the calculated sum by 2^k
    #[allow(clippy::cast_possible_truncation)]
    scale_binary_f32(exp, k as i32)
}

#[inline(always)]
#[must_use]
fn exp_approx_f64(x: f64) -> f64 {
    const LN_2: f64 = core::f64::consts::LN_2;
    const FRAC_1_LN_2: f64 = 1.0 / LN_2;
    const EXP_MIN: f64 = -745.133_219_101_941_2; // allows subnormal values
    const EXP_MAX: f64 = 709.782_712_893_384;

    if x.is_nan() {
        return f64::NAN;
    }
    if x > EXP_MAX {
        return f64::INFINITY;
    }
    if x < EXP_MIN {
        return 0.0;
    }

    // Argument reduction: x = k * ln(2) + r
    // We round to the nearest integer to keep the remainder 'r' as small as possible (-0.35 <= r <= 0.35)
    let k = (x * FRAC_1_LN_2).round();
    let r = x - k * LN_2;

    let exp = exp_poly7(r);

    // Correctly scale the calculated sum by 2^k
    #[allow(clippy::cast_possible_truncation)]
    scale_binary_f64(exp, k as i32)
}

#[inline(always)]
#[must_use]
fn exp2_approx_f32(x: f32) -> f32 {
    exp_approx_f32(x * core::f32::consts::LN_2)
}

#[inline(always)]
#[must_use]
fn exp2_approx_f64(x: f64) -> f64 {
    exp_approx_f64(x * core::f64::consts::LN_2)
}

/// Approximates ln(x) for f32 using range reduction and a Padé approximation.
#[inline]
#[must_use]
pub fn ln_approx_f32(x: f32) -> f32 {
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    // Range reduction: ln(x) = ln(m * 2^k) = ln(m) + k * ln(2)
    let (mut m, mut k) = mantissa_exponent_f32(x);
    // Narrow the range to [0.707, 1.414] for faster convergence
    if m > core::f32::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    } else if m < core::f32::consts::FRAC_1_SQRT_2 {
        m *= 2.0;
        k -= 1;
    }
    // Padé approximation around 1.0 using z = (m - 1) / (m + 1)
    let z = (m - 1.0) / (m + 1.0);
    let ln_m = ln_poly7(z);
    // ln(m*2^k) = ln(m) + k * ln(2)
    #[allow(clippy::cast_precision_loss)]
    {
        ln_m + (k as f32) * core::f32::consts::LN_2
    }
}

#[inline(always)]
#[must_use]
fn ln_approx_f64(x: f64) -> f64 {
    #[allow(clippy::cast_possible_truncation)]
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    // Range reduction: ln(x) = ln(m * 2^k) = ln(m) + k * ln(2)
    let (mut m, mut k) = mantissa_exponent_f64(x);
    // Narrow the range to [0.707, 1.414] for faster convergence
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    } else if m < core::f64::consts::FRAC_1_SQRT_2 {
        m *= 2.0;
        k -= 1;
    }
    // Padé approximation around 1.0 using z = (m - 1) / (m + 1)
    let z = (m - 1.0) / (m + 1.0);
    let ln_m = ln_poly7(z);
    // ln(m*2^k) = ln(m) + k * ln(2)
    #[allow(clippy::cast_precision_loss)]
    {
        ln_m + f64::from(k) * core::f64::consts::LN_2
    }
}

#[inline(always)]
#[must_use]
fn log2_approx_f32(x: f32) -> f32 {
    ln_approx_f32(x) * core::f32::consts::LOG2_E
}

#[inline(always)]
#[must_use]
fn log2_approx_f64(x: f64) -> f64 {
    ln_approx_f64(x) * core::f64::consts::LOG2_E
}

#[inline(always)]
#[must_use]
fn log10_approx_f32(x: f32) -> f32 {
    ln_approx_f32(x) * core::f32::consts::LOG10_E
}

#[inline(always)]
#[must_use]
fn log10_approx_f64(x: f64) -> f64 {
    ln_approx_f64(x) * core::f64::consts::LOG10_E
}

#[inline(always)]
#[must_use]
fn log_approx_f32(x: f32, base: f32) -> f32 {
    ln_approx_f32(x) / ln_approx_f32(base)
}

#[inline(always)]
#[must_use]
fn log_approx_f64(x: f64, base: f64) -> f64 {
    ln_approx_f64(x) / ln_approx_f64(base)
}

#[allow(clippy::float_cmp)]
#[inline]
#[must_use]
fn powf_approx_f32(base: f32, exponent: f32) -> f32 {
    if exponent == 0.0 || base == 1.0 {
        return 1.0;
    }
    if exponent.is_nan() || base.is_nan() {
        return f32::NAN;
    }
    if exponent.is_infinite() {
        let abs_base = base.abs();
        if abs_base == 1.0 {
            return 1.0;
        }
        let grows = (abs_base > 1.0) == (exponent > 0.0);
        return if grows { f32::INFINITY } else { 0.0 };
    }
    if base == 0.0 {
        let negative = base.is_sign_negative() && exponent % 2.0 != 0.0;
        let result = if exponent < 0.0 { f32::INFINITY } else { 0.0 };
        return if negative { -result } else { result };
    }
    if base.is_infinite() {
        let negative = base.is_sign_negative() && exponent % 2.0 != 0.0;
        let result = if exponent < 0.0 { 0.0 } else { f32::INFINITY };
        return if negative { -result } else { result };
    }
    if base < 0.0 {
        if exponent != exponent.trunc() {
            return f32::NAN;
        }
        let result = exp_approx_f32(exponent * ln_approx_f32(-base));
        return if exponent % 2.0 == 0.0 { result } else { -result };
    }
    exp_approx_f32(exponent * ln_approx_f32(base))
}

#[allow(clippy::float_cmp)]
#[inline]
#[must_use]
fn powf_approx_f64(base: f64, exponent: f64) -> f64 {
    if exponent == 0.0 || base == 1.0 {
        return 1.0;
    }
    if exponent.is_nan() || base.is_nan() {
        return f64::NAN;
    }
    if exponent.is_infinite() {
        let abs_base = base.abs();

        if abs_base == 1.0 {
            return 1.0;
        }
        let grows = (abs_base > 1.0) == (exponent > 0.0);
        return if grows { f64::INFINITY } else { 0.0 };
    }
    if base == 0.0 {
        let negative = base.is_sign_negative() && exponent % 2.0 != 0.0;
        let result = if exponent < 0.0 { f64::INFINITY } else { 0.0 };
        return if negative { -result } else { result };
    }
    if base.is_infinite() {
        let negative = base.is_sign_negative() && exponent % 2.0 != 0.0;
        let result = if exponent < 0.0 { 0.0 } else { f64::INFINITY };
        return if negative { -result } else { result };
    }
    if base < 0.0 {
        if exponent != exponent.trunc() {
            return f64::NAN;
        }
        let result = exp_approx_f64(exponent * ln_approx_f64(-base));
        return if exponent % 2.0 == 0.0 { result } else { -result };
    }
    exp_approx_f64(exponent * ln_approx_f64(base))
}

/// Takes x and returns (mantissa, exponent) with mantissa in the range [0.5, 1.0) or [-1.0, -0.5) for negative numbers.
#[inline]
fn mantissa_exponent_f32(x: f32) -> (f32, i32) {
    if x == 0.0 {
        return (0.0, 0);
    }
    let bits = x.to_bits();
    #[allow(clippy::cast_possible_wrap)]
    let exp_bits = ((bits >> 23) & 0xFF) as i32;
    if exp_bits == 0 {
        // Subnormal handling
        let (m, k) = mantissa_exponent_f32(x * 8_388_608.0); // scale up by 2^23
        return (m, k - 23);
    }
    let k = exp_bits - 126;
    let mantissa = (bits & 0x007F_FFFF) | 0x3F00_0000;
    (f32::from_bits(mantissa), k)
}

/// Takes x and returns (mantissa, exponent) with mantissa in the range
/// [0.5, 1.0) or [-1.0, -0.5) for negative numbers.
#[inline]
fn mantissa_exponent_f64(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (0.0, 0);
    }
    let bits = x.to_bits();
    #[allow(clippy::cast_possible_wrap)]
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    if exp_bits == 0 {
        // Subnormal handling
        let (m, k) = mantissa_exponent_f64(x * 4_503_599_627_370_496.0); // scale up by 2^52
        return (m, k - 52);
    }
    let k = exp_bits - 1022;
    let mantissa = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000;
    (f64::from_bits(mantissa), k)
}

#[inline]
fn round_shift_right(value: u64, shift: u32) -> u64 {
    if shift == 0 {
        return value;
    }
    if shift >= 64 {
        return 0;
    }
    let result = value >> shift;
    let remainder = value & ((1_u64 << shift) - 1);
    let halfway = 1_u64 << (shift - 1);
    if remainder > halfway || (remainder == halfway && result & 1 != 0) { result + 1 } else { result }
}

/// Returns x * 2^k.
#[inline]
fn scale_binary_f32(x: f32, k: i32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let mut exp = ((bits >> 23) & 0xFF).cast_signed();
    let mantissa = bits & 0x007F_FFFF;
    if exp == 0 {
        return scale_binary_f32(x * 8_388_608.0, k - 23);
    }
    exp += k;
    if exp >= 255 {
        return f32::from_bits(sign | 0x7F80_0000);
    }
    let full_mantissa = u64::from(mantissa | 0x0080_0000);
    if exp > 0 {
        return f32::from_bits(sign | (exp.cast_unsigned() << 23) | mantissa);
    }
    if exp < -24 {
        return f32::from_bits(sign);
    }
    let rounded = round_shift_right(full_mantissa, (1 - exp).cast_unsigned());
    if rounded >= 0x0080_0000 {
        return f32::from_bits(sign | 0x0080_0000);
    }
    #[allow(clippy::cast_possible_truncation)]
    f32::from_bits(sign | rounded as u32)
}

#[inline]
fn scale_binary_f64(x: f64, k: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let mut exp = ((bits >> 52) & 0x7FF) as i32;
    let mantissa = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0 {
        return scale_binary_f64(x * 4_503_599_627_370_496.0, k - 52);
    }
    exp += k;
    if exp >= 2047 {
        return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
    }
    let full_mantissa = mantissa | 0x0010_0000_0000_0000;
    #[allow(clippy::cast_sign_loss)]
    if exp > 0 {
        return f64::from_bits(sign | ((exp as u64) << 52) | mantissa);
    }
    if exp < -53 {
        return f64::from_bits(sign);
    }
    #[allow(clippy::cast_sign_loss)]
    let rounded = round_shift_right(full_mantissa, (1 - exp) as u32);
    if rounded >= 0x0010_0000_0000_0000 {
        return f64::from_bits(sign | 0x0010_0000_0000_0000);
    }
    f64::from_bits(sign | rounded)
}

#[cfg(test)]
mod test_logs {
    #![allow(clippy::float_cmp)]
    use super::*; // Brings custom functions into scope

    fn approx_equal(a: f32, b: f32, epsilon: f32) -> bool {
        if a.is_nan() && b.is_nan() {
            return true;
        }
        if a.is_infinite() && b.is_infinite() {
            return a.is_sign_positive() == b.is_sign_positive();
        }
        (a - b).abs() <= epsilon
    }

    #[cfg(feature = "libm")]
    #[test]
    fn test_ln_approx_f32() {
        let epsilon = 1e-20;
        assert!(approx_equal(libm::logf(1.0e-04), ln_approx_f32(1.0e-04), epsilon));
        assert!(approx_equal(libm::logf(1.0), ln_approx_f32(1.0), epsilon));
        assert!(approx_equal(libm::logf(1.0e04), ln_approx_f32(1.0e04), epsilon));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn test_log2_approx_f32() {
        let epsilon = 1e-20;
        assert!(approx_equal(libm::log2f(1.0e-04), log2_approx_f32(1.0e-04), epsilon));
        assert!(approx_equal(libm::log2f(1.0), log2_approx_f32(1.0), epsilon));
        assert!(approx_equal(libm::log2f(1.0e04), log2_approx_f32(1.0e04), epsilon));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn test_log10_approx_f32() {
        let epsilon = 1e-20;
        assert!(approx_equal(libm::log10f(1.0e-04), log10_approx_f32(1.0e-04), epsilon));
        assert!(approx_equal(libm::log10f(1.0), log10_approx_f32(1.0), epsilon));
        assert!(approx_equal(libm::log10f(1.0e04), log10_approx_f32(1.0e04), epsilon));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn test_log_approx_f32() {
        let epsilon = 1e-20;
        let base = 3.0;
        assert!(approx_equal(libm::logf(1.0e-04) / libm::logf(base), log_approx_f32(1.0e-04, base), epsilon));
        assert!(approx_equal(libm::logf(1.0) / libm::logf(base), log_approx_f32(1.0, base), epsilon));
        assert!(approx_equal(libm::logf(1.0e04) / libm::logf(base), log_approx_f32(1.0e04, base), epsilon));

        let base = 5.0;
        assert!(approx_equal(libm::logf(1.0e-04) / libm::logf(base), log_approx_f32(1.0e-04, base), epsilon));
        assert!(approx_equal(libm::logf(1.0) / libm::logf(base), log_approx_f32(1.0, base), epsilon));
        assert!(approx_equal(libm::logf(1.0e04) / libm::logf(base), log_approx_f32(1.0e04, base), epsilon));

        let base = 127.0;
        assert!(approx_equal(libm::logf(1.0e-04) / libm::logf(base), log_approx_f32(1.0e-04, base), epsilon));
        assert!(approx_equal(libm::logf(1.0) / libm::logf(base), log_approx_f32(1.0, base), epsilon));
        assert!(approx_equal(libm::logf(1.0e04) / libm::logf(base), log_approx_f32(1.0e04, base), epsilon));
    }
}
#[cfg(test)]
mod test_exp {
    #![allow(clippy::float_cmp)]
    use super::*; // Brings custom functions into scope

    /// Helper to check if two floats are approximately equal within a tolerance.
    fn approx_equal(a: f32, b: f32, max_error: f32) -> bool {
        if a.is_nan() && b.is_nan() {
            return true;
        }
        if a.is_infinite() && b.is_infinite() {
            return a.is_sign_positive() == b.is_sign_positive();
        }
        (a - b).abs() <= max_error
    }

    #[test]
    fn test_scale_binary_f32() {
        // Test standard powers of 2 multiplication
        assert_eq!(scale_binary_f32(1.0, 3), 8.0); // 1 * 2^3 = 8
        assert_eq!(scale_binary_f32(1.5, 2), 6.0); // 1.5 * 2^2 = 6
        assert_eq!(scale_binary_f32(16.0, -2), 4.0); // 16 * 2^-2 = 4

        // Test sign preservation
        assert_eq!(scale_binary_f32(-2.0, 2), -8.0);

        // Test identity property
        assert_eq!(scale_binary_f32(5.23, 0), 5.23);

        // Test extreme scaling and limits
        assert_eq!(scale_binary_f32(1.0, 150), f32::INFINITY); // Overflows smoothly
        assert_eq!(scale_binary_f32(1.0, -150), 0.0); // Underflows smoothly to 0
    }

    #[test]
    fn test_scale_binary_f64() {
        // Test standard powers of 2 multiplication
        assert_eq!(scale_binary_f64(1.0, 3), 8.0); // 1 * 2^3 = 8
        assert_eq!(scale_binary_f64(1.5, 2), 6.0); // 1.5 * 2^2 = 6
        assert_eq!(scale_binary_f64(16.0, -2), 4.0); // 16 * 2^-2 = 4

        // Test sign preservation
        assert_eq!(scale_binary_f64(-2.0, 2), -8.0);

        // Test identity property
        assert_eq!(scale_binary_f64(5.23, 0), 5.23);

        // Test extreme scaling and limits
        assert_eq!(scale_binary_f64(1.0, 1024), f64::INFINITY); // Overflows smoothly
        assert_eq!(scale_binary_f64(1.0, -1075), 0.0); // Underflows smoothly to 0
    }

    #[test]
    fn test_exp_approx_f32() {
        // Test standard values against hardware implementation
        assert!(approx_equal(1.0, exp_approx_f32(0.0), 1e-8));
        #[cfg(feature = "libm")]
        assert!(approx_equal(libm::expf(-1.0), exp_approx_f32(-1.0), 1e-12));

        // Test slightly larger inputs where scaling matters
        #[cfg(feature = "libm")]
        assert!(approx_equal(libm::expf(4.5), exp_approx_f32(4.5), 8e-6));

        // Test extreme limits
        assert_eq!(exp_approx_f32(90.0), f32::INFINITY);
        assert_eq!(exp_approx_f32(-110.0), 0.0);
    }

    #[cfg(feature = "libm")]
    #[test]
    fn test_ln_approx_f32() {
        // Test standard values
        assert!(approx_equal(0.0, ln_approx_f32(1.0), 1e-20));
        assert!(approx_equal(libm::logf(2.0), ln_approx_f32(2.0), 1e-20));
        assert!(approx_equal(libm::logf(10.0), ln_approx_f32(10.0), 1e-20));
        assert!(approx_equal(libm::logf(0.5), ln_approx_f32(0.5), 1e-20));

        // Test domain safety limits
        assert_eq!(ln_approx_f32(0.0), f32::NEG_INFINITY);
        assert!(ln_approx_f32(-1.0).is_nan());
    }

    #[test]
    fn test_ln_special_cases() {
        assert_eq!(ln_approx_f64(0.0), f64::NEG_INFINITY);
        assert!(ln_approx_f64(-1.0).is_nan());
    }

    #[test]
    fn test_powf_approx_f32() {
        // Test basic integer powers using full pipeline
        assert!(approx_equal(powf_approx_f32(2.0, 3.0), 8.0, 1e-20)); // 2^3
        assert!(approx_equal(powf_approx_f32(5.0, -1.0), 0.2, 2e-8)); // 5^-1

        // Test fractional powers (square roots)
        assert!(approx_equal(powf_approx_f32(9.0, 0.5), 3.0, 1e-10)); // √9

        // Test negative bases with integer exponents
        assert!(approx_equal(powf_approx_f32(-2.0, 3.0), -8.0, 1e-20)); // (-2)^3
        assert!(approx_equal(powf_approx_f32(-2.0, 4.0), 16.0, 1e-20)); // (-2)^4
        //assert_eq!(custom_no_std_powf_f32(-2.0, 4.0), 16.0);    // (-2)^4

        // Test negative base with fractional exponent (should yield NaN)
        assert!(powf_approx_f32(-4.0, 0.5).is_nan());
    }
    #[test]
    fn test_mantissa_exponent_subnormal_f32() {
        let x = f32::from_bits(1);
        let (m, k) = mantissa_exponent_f32(x);

        assert!((0.5..1.0).contains(&m));
        assert!((m * 2.0_f32.powi(k) - x).abs() < 3e-45);
    }

    #[test]
    fn test_mantissa_exponent_subnormal_f64() {
        let x = f64::from_bits(1);
        let (m, k) = mantissa_exponent_f64(x);

        assert!((0.5..1.0).contains(&m));
        assert!((m * 2.0_f64.powi(k) - x).abs() < 8e-324);
    }

    #[test]
    fn test_scale_binary_rounding_f64() {
        let min = f64::from_bits(1);

        assert_eq!(scale_binary_f64(1.5, -1075), min);
        assert_eq!(scale_binary_f64(1.0, -1075), 0.0);
        assert_eq!(scale_binary_f64(3.0, -1075), 2.0 * min);
    }

    #[test]
    fn test_scale_binary_rounding_f32() {
        let min = f32::from_bits(1);

        assert_eq!(scale_binary_f32(1.5, -150), min);
        assert_eq!(scale_binary_f32(1.0, -150), 0.0);
        assert_eq!(scale_binary_f32(3.0, -150), 2.0 * min);
    }

    #[test]
    fn test_powf_special_cases() {
        assert_eq!(powf_approx_f32(0.0, -2.0), f32::INFINITY);
        assert_eq!(powf_approx_f64(0.0, -2.0), f64::INFINITY);

        assert_eq!(powf_approx_f32(-0.0, 3.0), -0.0);
        assert_eq!(powf_approx_f64(-0.0, 3.0), -0.0);

        assert_eq!(powf_approx_f32(-2.0, 3.0), -8.0);
        assert_eq!(powf_approx_f64(-2.0, 3.0), -8.0);
    }
}
#[cfg(test)]
mod tests {
    #![allow(unused)]
    use super::*;
    use approx::assert_abs_diff_eq;
    macro_rules! assert_near {
        ($left:expr, $right:expr) => {
            approx::assert_abs_diff_eq!($left, $right, epsilon = 4e-6);
        };
    }

    #[cfg(feature = "libm")]
    #[test]
    fn asin() {
        assert_abs_diff_eq!(0.0_f32.asin(), libm::asinf(0.0));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn sin() {
        assert_near!(sin_approx_f32(10.0_f32.to_radians()), libm::sinf(10.0_f32.to_radians()));
        assert_near!(sin_approx_f32(20.0_f32.to_radians()), libm::sinf(20.0_f32.to_radians()));
        assert_near!(sin_approx_f32(30.0_f32.to_radians()), libm::sinf(30.0_f32.to_radians()));
        assert_near!(sin_approx_f32(40.0_f32.to_radians()), libm::sinf(40.0_f32.to_radians()));
        assert_near!(sin_approx_f32(50.0_f32.to_radians()), libm::sinf(50.0_f32.to_radians()));
        assert_near!(sin_approx_f32(60.0_f32.to_radians()), libm::sinf(60.0_f32.to_radians()));
        assert_near!(sin_approx_f32(70.0_f32.to_radians()), libm::sinf(70.0_f32.to_radians()));
        assert_near!(sin_approx_f32(80.0_f32.to_radians()), libm::sinf(80.0_f32.to_radians()));
        assert_near!(sin_approx_f32(90.0_f32.to_radians()), libm::sinf(90.0_f32.to_radians()));
        assert_near!(sin_approx_f32(100.0_f32.to_radians()), libm::sinf(100.0_f32.to_radians()));
        assert_near!(sin_approx_f32(110.0_f32.to_radians()), libm::sinf(110.0_f32.to_radians()));
        assert_near!(sin_approx_f32(120.0_f32.to_radians()), libm::sinf(120.0_f32.to_radians()));
        assert_near!(sin_approx_f32(130.0_f32.to_radians()), libm::sinf(130.0_f32.to_radians()));
        assert_near!(sin_approx_f32(140.0_f32.to_radians()), libm::sinf(140.0_f32.to_radians()));
        assert_near!(sin_approx_f32(150.0_f32.to_radians()), libm::sinf(150.0_f32.to_radians()));
        assert_near!(sin_approx_f32(160.0_f32.to_radians()), libm::sinf(160.0_f32.to_radians()));
        assert_near!(sin_approx_f32(170.0_f32.to_radians()), libm::sinf(170.0_f32.to_radians()));
        assert_near!(sin_approx_f32(180.0_f32.to_radians()), libm::sinf(180.0_f32.to_radians()));
        assert_near!(sin_approx_f32(190.0_f32.to_radians()), libm::sinf(190.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-10.0_f32.to_radians()), libm::sinf(-10.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-20.0_f32.to_radians()), libm::sinf(-20.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-30.0_f32.to_radians()), libm::sinf(-30.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-40.0_f32.to_radians()), libm::sinf(-40.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-50.0_f32.to_radians()), libm::sinf(-50.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-60.0_f32.to_radians()), libm::sinf(-60.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-70.0_f32.to_radians()), libm::sinf(-70.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-80.0_f32.to_radians()), libm::sinf(-80.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-90.0_f32.to_radians()), libm::sinf(-90.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-100.0_f32.to_radians()), libm::sinf(-100.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-110.0_f32.to_radians()), libm::sinf(-110.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-120.0_f32.to_radians()), libm::sinf(-120.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-130.0_f32.to_radians()), libm::sinf(-130.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-140.0_f32.to_radians()), libm::sinf(-140.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-150.0_f32.to_radians()), libm::sinf(-150.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-160.0_f32.to_radians()), libm::sinf(-160.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-170.0_f32.to_radians()), libm::sinf(-170.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-180.0_f32.to_radians()), libm::sinf(-180.0_f32.to_radians()));
        assert_near!(sin_approx_f32(-190.0_f32.to_radians()), libm::sinf(-190.0_f32.to_radians()));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn cos() {
        assert_near!(cos_approx_f32(10.0_f32.to_radians()), libm::cosf(10.0_f32.to_radians()));
        assert_near!(cos_approx_f32(20.0_f32.to_radians()), libm::cosf(20.0_f32.to_radians()));
        assert_near!(cos_approx_f32(30.0_f32.to_radians()), libm::cosf(30.0_f32.to_radians()));
        assert_near!(cos_approx_f32(40.0_f32.to_radians()), libm::cosf(40.0_f32.to_radians()));
        assert_near!(cos_approx_f32(50.0_f32.to_radians()), libm::cosf(50.0_f32.to_radians()));
        assert_near!(cos_approx_f32(60.0_f32.to_radians()), libm::cosf(60.0_f32.to_radians()));
        assert_near!(cos_approx_f32(70.0_f32.to_radians()), libm::cosf(70.0_f32.to_radians()));
        assert_near!(cos_approx_f32(80.0_f32.to_radians()), libm::cosf(80.0_f32.to_radians()));
        assert_near!(cos_approx_f32(90.0_f32.to_radians()), libm::cosf(90.0_f32.to_radians()));
        assert_near!(cos_approx_f32(100.0_f32.to_radians()), libm::cosf(100.0_f32.to_radians()));
        assert_near!(cos_approx_f32(110.0_f32.to_radians()), libm::cosf(110.0_f32.to_radians()));
        assert_near!(cos_approx_f32(120.0_f32.to_radians()), libm::cosf(120.0_f32.to_radians()));
        assert_near!(cos_approx_f32(130.0_f32.to_radians()), libm::cosf(130.0_f32.to_radians()));
        assert_near!(cos_approx_f32(140.0_f32.to_radians()), libm::cosf(140.0_f32.to_radians()));
        assert_near!(cos_approx_f32(150.0_f32.to_radians()), libm::cosf(150.0_f32.to_radians()));
        assert_near!(cos_approx_f32(160.0_f32.to_radians()), libm::cosf(160.0_f32.to_radians()));
        assert_near!(cos_approx_f32(170.0_f32.to_radians()), libm::cosf(170.0_f32.to_radians()));
        assert_near!(cos_approx_f32(180.0_f32.to_radians()), libm::cosf(180.0_f32.to_radians()));
        assert_near!(cos_approx_f32(190.0_f32.to_radians()), libm::cosf(190.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-10.0_f32.to_radians()), libm::cosf(-10.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-20.0_f32.to_radians()), libm::cosf(-20.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-30.0_f32.to_radians()), libm::cosf(-30.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-40.0_f32.to_radians()), libm::cosf(-40.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-50.0_f32.to_radians()), libm::cosf(-50.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-60.0_f32.to_radians()), libm::cosf(-60.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-70.0_f32.to_radians()), libm::cosf(-70.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-80.0_f32.to_radians()), libm::cosf(-80.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-90.0_f32.to_radians()), libm::cosf(-90.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-100.0_f32.to_radians()), libm::cosf(-100.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-110.0_f32.to_radians()), libm::cosf(-110.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-120.0_f32.to_radians()), libm::cosf(-120.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-130.0_f32.to_radians()), libm::cosf(-130.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-140.0_f32.to_radians()), libm::cosf(-140.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-150.0_f32.to_radians()), libm::cosf(-150.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-160.0_f32.to_radians()), libm::cosf(-160.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-170.0_f32.to_radians()), libm::cosf(-170.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-180.0_f32.to_radians()), libm::cosf(-180.0_f32.to_radians()));
        assert_near!(cos_approx_f32(-190.0_f32.to_radians()), libm::cosf(-190.0_f32.to_radians()));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn sin_cos() {
        let (sin, cos) = 0.0_f32.sin_cos();
        assert_near!(sin, libm::sinf(0.0));
        assert_near!(cos, libm::cosf(0.0));

        let (sin, cos) = 10.0_f32.to_radians().sin_cos();
        assert_near!(sin, libm::sinf(10.0_f32.to_radians()));
        assert_near!(cos, libm::cosf(10.0_f32.to_radians()));

        let (sin, cos) = (-10.0_f32).to_radians().sin_cos();
        assert_near!(sin, libm::sinf(-10.0_f32.to_radians()));
        assert_near!(cos, libm::cosf(-10.0_f32.to_radians()));

        let (sin, cos) = 110.0_f32.to_radians().sin_cos();
        assert_near!(sin, libm::sinf(110.0_f32.to_radians()));
        assert_near!(cos, libm::cosf(110.0_f32.to_radians()));

        let (sin, cos) = (-110.0_f32).to_radians().sin_cos();
        assert_near!(sin, libm::sinf(-110.0_f32.to_radians()));
        assert_near!(cos, libm::cosf(-110.0_f32.to_radians()));
    }
    #[cfg(feature = "libm")]
    #[test]
    fn atan2() {
        assert_abs_diff_eq!(0.0_f32.atan2(1.0), 0.0);
        assert_abs_diff_eq!(libm::atan2f(0.0, 1.0), 0.0);

        assert_abs_diff_eq!(1.0_f32.atan2(0.0), libm::atan2f(1.0, 0.0));
        assert_abs_diff_eq!(-1.0_f32.atan2(0.0), libm::atan2f(-1.0, 0.0));

        assert_abs_diff_eq!(0.0_f32.atan2(1.0), libm::atan2f(0.0, 1.0));
        assert_abs_diff_eq!(0.1_f32.atan2(1.0), libm::atan2f(0.1, 1.0));
        assert_abs_diff_eq!(0.5_f32.atan2(1.0), libm::atan2f(0.5, 1.0));
        assert_abs_diff_eq!(1.0_f32.atan2(1.0), libm::atan2f(1.0, 1.0));
        assert_abs_diff_eq!(2.0_f32.atan2(1.0), libm::atan2f(2.0, 1.0));
        assert_abs_diff_eq!(8.0_f32.atan2(1.0), libm::atan2f(8.0, 1.0));
        assert_abs_diff_eq!(1000.0_f32.atan2(0.0), libm::atan2f(1000.0, 0.0));

        assert_abs_diff_eq!(-0.1_f32.atan2(1.0), libm::atan2f(-0.1, 1.0));
        assert_abs_diff_eq!(-0.5_f32.atan2(1.0), libm::atan2f(-0.5, 1.0));
        assert_abs_diff_eq!(-1.0_f32.atan2(1.0), libm::atan2f(-1.0, 1.0));
        assert_abs_diff_eq!(-2.0_f32.atan2(1.0), libm::atan2f(-2.0, 1.0));
        assert_abs_diff_eq!(-8.0_f32.atan2(1.0), libm::atan2f(-8.0, 1.0));
        assert_abs_diff_eq!(-1000.0_f32.atan2(0.0), libm::atan2f(-1000.0, 0.0));
    }

    #[cfg(feature = "libm")]
    #[test]
    fn atan2_approx() {
        assert_abs_diff_eq!(atan2_approx_f32(0.0, 0.0), libm::atan2f(0.0, 0.0), epsilon = 1.0e-20);

        assert_abs_diff_eq!(atan2_approx_f32(0.0, 1.0), libm::atan2f(0.0, 1.0), epsilon = 1.0e-20);
        assert_abs_diff_eq!(atan2_approx_f32(0.1, 1.0), libm::atan2f(0.1, 1.0), epsilon = 1.6e-6); // 0.09966865
        assert_abs_diff_eq!(atan2_approx_f32(0.5, 1.0), libm::atan2f(0.5, 1.0), epsilon = 9.0e-6); // 0.4636476
        assert_abs_diff_eq!(atan2_approx_f32(1.0, 1.0), libm::atan2f(1.0, 1.0), epsilon = 3.0e-5); // 0.7853982, PI/4
        assert_abs_diff_eq!(atan2_approx_f32(2.0, 1.0), libm::atan2f(2.0, 1.0), epsilon = 9.0e-6); // 1.1071488
        assert_abs_diff_eq!(atan2_approx_f32(8.0, 1.0), libm::atan2f(8.0, 1.0), epsilon = 9.0e-6);
        assert_abs_diff_eq!(atan2_approx_f32(100.0, 1.0), libm::atan2f(100.00, 1.0), epsilon = 4.0e-7);
        assert_abs_diff_eq!(atan2_approx_f32(1000.0, 1.0), libm::atan2f(1000.0, 1.0), epsilon = 2.0e-7);

        assert_abs_diff_eq!(atan2_approx_f32(-0.1, 1.0), libm::atan2f(-0.1, 1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-0.5, 1.0), libm::atan2f(-0.5, 1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-1.0, 1.0), libm::atan2f(-1.0, 1.0), epsilon = 3.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-2.0, 1.0), libm::atan2f(-2.0, 1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-8.0, 1.0), libm::atan2f(-8.0, 1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-100.0, 1.0), libm::atan2f(-100.00, 1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-1000.0, 1.0), libm::atan2f(-1000.0, 1.0), epsilon = 1.0e-5);

        assert_abs_diff_eq!(atan2_approx_f32(0.0, -1.0), libm::atan2f(0.0, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(0.1, -1.0), libm::atan2f(0.1, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(0.5, -1.0), libm::atan2f(0.5, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(1.0, -1.0), libm::atan2f(1.0, -1.0), epsilon = 3.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(2.0, -1.0), libm::atan2f(2.0, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(8.0, -1.0), libm::atan2f(8.0, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(100.0, -1.0), libm::atan2f(100.00, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(1000.0, -1.0), libm::atan2f(1000.0, -1.0), epsilon = 1.0e-5);

        assert_abs_diff_eq!(atan2_approx_f32(-0.1, -1.0), libm::atan2f(-0.1, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-0.5, -1.0), libm::atan2f(-0.5, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-1.0, -1.0), libm::atan2f(-1.0, -1.0), epsilon = 3.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-2.0, -1.0), libm::atan2f(-2.0, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-8.0, -1.0), libm::atan2f(-8.0, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-100.0, -1.0), libm::atan2f(-100.00, -1.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-1000.0, -1.0), libm::atan2f(-1000.0, -1.0), epsilon = 1.0e-5);

        assert_abs_diff_eq!(atan2_approx_f32(0.1, 0.0), libm::atan2f(0.1, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(0.1, 0.0), libm::atan2f(0.1, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(0.5, 0.0), libm::atan2f(0.5, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(1.0, 0.0), libm::atan2f(1.0, 0.0), epsilon = 3.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(2.0, 0.0), libm::atan2f(2.0, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(8.0, 0.0), libm::atan2f(8.0, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(100.0, 0.0), libm::atan2f(100.00, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(1000.0, 0.0), libm::atan2f(1000.0, 0.0), epsilon = 1.0e-5);

        assert_abs_diff_eq!(atan2_approx_f32(-0.1, 0.0), libm::atan2f(-0.1, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-0.1, 0.0), libm::atan2f(-0.1, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-0.5, 0.0), libm::atan2f(-0.5, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-1.0, 0.0), libm::atan2f(-1.0, 0.0), epsilon = 3.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-2.0, 0.0), libm::atan2f(-2.0, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-8.0, 0.0), libm::atan2f(-8.0, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-100.0, 0.0), libm::atan2f(-100.00, 0.0), epsilon = 1.0e-5);
        assert_abs_diff_eq!(atan2_approx_f32(-1000.0, 0.0), libm::atan2f(-1000.0, 0.0), epsilon = 1.0e-5);
    }
}
