#pragma once

namespace packed_group {

struct Stencil {
    double cp, cm, wp, wm;
};

MD_HD double velocity_from_stencils(Stencil coarse, Stencil fine, double c, double hc, double hw) {
    const double ah = (fine.cp-fine.cm)/hc, bh = (fine.wp-fine.wm)/hw;
    const double a = (4.*ah-(coarse.cp-coarse.cm)/(2.*hc))/3.;
    const double b = (4.*bh-(coarse.wp-coarse.wm)/(2.*hw))/3.;
    const double den = a+b;
    if (MD_FABS(den) > 64.*DBL_EPSILON*(MD_FABS(a)+MD_FABS(b))) {
        const double u = c*(a/den);
        const double ea = MD_FABS(a-ah)+16.*DBL_EPSILON*(MD_FABS(fine.cp)+MD_FABS(fine.cm))/hc;
        const double eb = MD_FABS(b-bh)+16.*DBL_EPSILON*(MD_FABS(fine.wp)+MD_FABS(fine.wm))/hw;
        const double error = c*(MD_FABS(b/den)*ea+MD_FABS(a/den)*eb)/MD_FABS(den);
        if (std::isfinite(u) && u > 0. && error <= 2.5e-5*MD_FMAX(c, u)) return u;
    }
    return NAN;
}

}  // namespace packed_group
