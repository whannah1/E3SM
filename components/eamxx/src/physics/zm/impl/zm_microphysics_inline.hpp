#ifndef ZM_MICROPHYSICS_INLINE_HPP
#define ZM_MICROPHYSICS_INLINE_HPP

//==================================================================================================
// ZM convective microphysics (zm_microp), ported from EAM zm_microphysics.F90 (zm_mphy) and
// nucleate_ice_conv.F90 (nucleati_conv) - Song and Zhang (2011, J. Clim.)
//
// This file is included inside struct Functions (like zm_inline_functions.hpp).
//
// Port notes:
//  - The routines are serial for a single column and must be called from a single thread
//    (e.g. inside Kokkos::single). They are a direct transcription of the Fortran, which
//    keeps the Fortran 1-based level indexing internally: inputs are copied into 1-based
//    work arrays (index 1..pver, interfaces 1..pverp) and outputs are copied back.
//  - Process rates that are only used at the level being computed are local scalars.
//    History-only diagnostics of the Fortran (autolm, accrlm, ...) are not computed,
//    except the ones that feed back on the state (fhmlm, fhmrm, dsfm, dsfn).
//  - Aerosols: EAMxx has no modal aerosol state for ZM, so the aerosol-dependent pieces use
//    prescribed number concentrations (runtime options, see ZmRuntimeOpt):
//      zm_microp_ccn [#/cm3] replaces the activated number from actdrop_mam_calc
//                            (number of droplets activated, applied as in the modal branch)
//      zm_microp_so4 [#/cm3] sulfate (aitken, D>0.1um) number for nucleati_conv
//      zm_microp_dst [#/cm3] dust (coarse) number for nucleati_conv and contact freezing
//    Everything else follows the modal-aerosol branch of the Fortran (soot nucleation off,
//    Bigg immersion freezing, contact freezing on dust only).
//==================================================================================================

// number of 1-based work arrays used by zm_mphy (size pver+2 each)
static constexpr int zm_mphy_num_work = 80;

//--------------------------------------------------------------------------------------------------
// Liu and Penner (2005) ice nucleation - heterogeneous immersion (hetero) and homogeneous (hf)

KOKKOS_INLINE_FUNCTION
static void zm_mphy_hetero(const Real T, const Real ww, const Real Ns, Real& Nis, Real& Nid)
{
  const Real A11 = 0.0263, A12 = -0.0185, A21 = 2.758, A22 = 1.3221;
  const Real B11 = -0.008, B12 = -0.0468, B21 = -0.2667, B22 = -1.4588;
  // ice from immersion nucleation (cm^-3)
  const Real B = (A11+B11*Kokkos::log(Ns)) * Kokkos::log(ww) + (A12+B12*Kokkos::log(Ns));
  const Real C =  A21+B21*Kokkos::log(Ns);
  Nis = Kokkos::exp(A22) * Kokkos::pow(Ns,B22) * Kokkos::exp(B*T) * Kokkos::pow(ww,C);
  Nis = Kokkos::min(Nis,Ns);
  Nid = 0; // don't include deposition nucleation for cirrus clouds when T<-37C
}

KOKKOS_INLINE_FUNCTION
static void zm_mphy_hf(const Real T, const Real ww, const Real RH, const Real subgrid,
                       const Real Na, Real& Ni)
{
  const Real A1_fast = 0.0231, A21_fast = -1.6387, A22_fast = -6.045;
  const Real B1_fast = -0.008, B21_fast = -0.042,  B22_fast = -0.112;
  const Real C1_fast = 0.0739, C2_fast  = 1.2372;
  const Real A1_slow = -0.3949, A2_slow = 1.282;
  const Real B1_slow = -0.0156, B2_slow = 0.0111, B3_slow = 0.0217;
  const Real C1_slow = 0.120,   C2_slow = 2.312;
  Ni = 0;
  // RHw parameters
  const Real A = 6.0e-4*Kokkos::log(ww)+6.6e-3;
  const Real B = 6.0e-2*Kokkos::log(ww)+1.052;
  const Real C = 1.68  *Kokkos::log(ww)+129.35;
  const Real RHw = (A*T*T+B*T+C)*0.01;
  if ((T <= -37.0) && ((RH*subgrid) >= RHw)) {
    const Real regm = 6.07*Kokkos::log(ww)-55.0;
    if (T >= regm) { // fast-growth regime
      Real A2_fast, B2_fast;
      if (T > -64.0) { A2_fast = A21_fast; B2_fast = B21_fast; }
      else           { A2_fast = A22_fast; B2_fast = B22_fast; }
      const Real k1_fast = Kokkos::exp(A2_fast + B2_fast*T + C2_fast*Kokkos::log(ww));
      const Real k2_fast = A1_fast+B1_fast*T+C1_fast*Kokkos::log(ww);
      Ni = k1_fast*Kokkos::pow(Na,k2_fast);
      Ni = Kokkos::min(Ni,Na);
    } else {         // slow-growth regime
      const Real k1_slow = Kokkos::exp(A2_slow + (B2_slow+B3_slow*Kokkos::log(ww))*T + C2_slow*Kokkos::log(ww));
      const Real k2_slow = A1_slow+B1_slow*T+C1_slow*Kokkos::log(ww);
      Ni = k1_slow*Kokkos::pow(Na,k2_slow);
      Ni = Kokkos::min(Ni,Na);
    }
  }
}

// nucleati_conv with zm_microp=.true. (subgrid = 1), cldn = 1, nfice = 0
// returns the nucleated ice number in [#/kg]
KOKKOS_INLINE_FUNCTION
static Real zm_mphy_nucleati_conv(const Real wbar, const Real tair, const Real relhum,
                                  const Real qc, const Real rhoair, const Real so4_num,
                                  const Real dst_num, const Real soot_num)
{
  const Real cldn = 1;
  Real ni = 0;
  const Real tc = tair - 273.15;
  Real niimm = 0, nidep = 0, nihf = 0, n1 = 0, nimey = 0;
  if (so4_num >= 1.0e-10 && (soot_num+dst_num) >= 1.0e-10 && cldn > 0) {
    const Real subgrid = 1.0;
    if ((tc <= -35.0) &&
        ((relhum*goffgratch_svp_water(tair)/goffgratch_svp_ice(tair)*subgrid) >= 1.2)) {
      const Real A = -1.4938 * Kokkos::log(soot_num+dst_num) + 12.884;
      const Real B = -10.41  * Kokkos::log(soot_num+dst_num) - 67.69;
      const Real regm = A * Kokkos::log(wbar) + B;
      if (tc > regm) { // heterogeneous nucleation only
        if (tc < -40. && wbar > 1.) {
          zm_mphy_hf(tc,wbar,relhum,subgrid,so4_num,nihf);
          niimm = 0; nidep = 0; n1 = nihf;
        } else {
          zm_mphy_hetero(tc,wbar,soot_num+dst_num,niimm,nidep);
          nihf = 0; n1 = niimm+nidep;
        }
      } else if (tc < regm-5.) { // homogeneous nucleation only
        zm_mphy_hf(tc,wbar,relhum,subgrid,so4_num,nihf);
        niimm = 0; nidep = 0; n1 = nihf;
      } else { // transition between homogeneous and heterogeneous
        if (tc < -40. && wbar > 1.) {
          zm_mphy_hf(tc,wbar,relhum,subgrid,so4_num,nihf);
          niimm = 0; nidep = 0; n1 = nihf;
        } else {
          zm_mphy_hf(regm-5.,wbar,relhum,subgrid,so4_num,nihf);
          zm_mphy_hetero(regm,wbar,soot_num+dst_num,niimm,nidep);
          if (nihf <= (niimm+nidep)) {
            n1 = nihf;
          } else {
            n1 = (niimm+nidep)*Kokkos::pow((niimm+nidep)/nihf,(tc-regm)/5.);
          }
        }
      }
      ni = n1;
    }
  }
  // deposition/condensation nucleation in mixed clouds (-40<T<0C) (Meyers, 1992)
  if (tc < 0. && tc > -37. && qc > 1.e-12) {
    const Real esl = goffgratch_svp_water(tair);
    const Real esi = goffgratch_svp_ice(tair);
    const Real deles = (esl - esi);
    nimey = 1.e-3*Kokkos::exp(12.96*deles/esi - 0.639);
  } else {
    nimey = 0;
  }
  Real nuci = ni+nimey;
  if (nuci > 9999. || nuci < 0.) nuci = 0;
  return nuci*1.e+6/rhoair; // change unit from #/cm3 to #/kg
}

//--------------------------------------------------------------------------------------------------
// zm_mphy: microphysics for the ZM updraft (one column, serial)
//
// Level indices jb, jt, jlcl and msg are C++ (0-based) values. The 1-D input/output views are
// 0-based over mid-levels (pver) except zf, which is over interfaces (pverp).
// Units follow the Fortran: mass fluxes normalized by cloud base mass flux, rates per length.

KOKKOS_INLINE_FUNCTION
static void zm_mphy(
  // Inputs
  const Int pver, const Int msg,
  const Int jb_c, const Int jt_c, const Int jlcl_c,
  const Real deltat,          // time step [s]
  const Real auto_fac,        // droplet-rain autoconversion enhancement factor
  const Real accr_fac,        // droplet-rain accretion enhancement factor
  const Real dcs,             // autoconversion size threshold for cloud ice to snow [m]
  const Real ccn_num,         // prescribed activated droplet number [#/cm3]
  const Real so4_num_in,      // prescribed sulfate number for ice nucleation [#/cm3]
  const Real dst_num_in,      // prescribed dust number for ice nucleation [#/cm3]
  const Real eps0,            // lambda_max (>0 if the column has an updraft)
  const uview_1d<const Real>& su_c,   // normalized dry static energy of updraft
  const uview_1d<const Real>& qu_c,   // spec hum of updraft
  const uview_1d<const Real>& mu_c,   // updraft mass flux
  const uview_1d<const Real>& du_c,   // detrainment rate of updraft
  const uview_1d<const Real>& eu_c,   // entrainment rate of updraft
  const uview_1d<const Real>& zf_c,   // height of interfaces (pverp)
  const uview_1d<const Real>& pm_c,   // pressure of env [mb]
  const uview_1d<const Real>& te_c,   // temp of env
  const uview_1d<const Real>& qe_c,   // spec. humidity of env
  const uview_1d<const Real>& gamhat_c, // gamma=L/cp(dq*/dT) at interface
  const uview_1d<const Real>& cmel_c, // condensation rate of updraft (liquid)
  const uview_1d<const Real>& cmei_c, // condensation rate of updraft (ice)
  // Workspace: (zm_mphy_num_work, pver+2), used with 1-based level indices
  const uview_2d<Real>& ws,
  // Outputs (0-based, pver)
  const uview_1d<Real>& qc_o,    // cloud water mixing ratio (kg/kg)
  const uview_1d<Real>& qi_o,    // cloud ice mixing ratio (kg/kg)
  const uview_1d<Real>& qcde_o,  // cloud water for detrainment (kg/kg)
  const uview_1d<Real>& qide_o,  // cloud ice for detrainment (kg/kg)
  const uview_1d<Real>& qnide_o, // snow for detrainment (kg/kg)
  const uview_1d<Real>& ncde_o,  // cloud water number for detrainment (1/kg)
  const uview_1d<Real>& nide_o,  // cloud ice number for detrainment (1/kg)
  const uview_1d<Real>& nsde_o,  // snow number for detrainment (1/kg)
  const uview_1d<Real>& rprd_o,  // rate of production of precip
  const uview_1d<Real>& sprd_o,  // rate of production of snow/graupel
  const uview_1d<Real>& frz_o)   // rate of freezing
{
  //------------------------------------------------------------------------------------------------
  // constants (zm_microphysics module and zm_mphyi)
  const Real pi     = 3.14159265358979323846;
  const Real grav   = PC::gravit.value;
  const Real cp     = PC::Cpair.value;
  const Real rd     = PC::Rair.value;
  const Real tmelt  = PC::Tmelt.value;
  const Real xlf    = PC::LatIce.value;
  const Real rhow   = 1000., rhoi = 500., rhog = 400., rhosn = 100.;
  const Real as = 11.72, bs = 0.41, ai = 700., bi = 1.;
  const Real ar = 841.99667, br = 0.8, ag = 19.3, bg = 0.37;
  const Real ci = rhoi*pi/6., di = 3.;
  const Real cs = rhosn*pi/6., ds = 3.;
  const Real cg = rhog*pi/6., dg = 3.;
  const Real Eii = 0.1, ecr = 1.0, ecg = 0.7;
  const Real bimm = 100., aimm = 0.66;
  const Real rhosu = 85000./(PC::Rair.value * tmelt);
  const Real mi0 = 4./3.*pi*rhoi*(10.e-6)*(10.e-6)*(10.e-6);
  const Real mg0 = 1.6E-10;
  const Real mmult = 4./3.*pi*rhoi*Kokkos::pow(5.e-6,3.);
  const Real Ka_b = 2.4e-2, Ls_b = 2.834e6, Rv_b = 461.;
  const Real cons14 = Kokkos::tgamma(bg+3.)*pi/4.*ecg;
  const Real cons16 = Kokkos::tgamma(bi+3.)*pi/4.*ecg;
  const Real cons17 = 4.*2.*3.*rhosu*pi*ecg*ecg*Kokkos::tgamma(2.*bs+2.)/(8.*(rhog-rhosn));
  const Real cons18 = rhosn*rhosn;
  const Real cons19 = rhow*rhow;
  const Real cons24 = pi/4.*ecr*Kokkos::tgamma(br+3.);
  const Real cons25 = pi*pi/24.*rhow*ecr*Kokkos::tgamma(br+6.);
  const Real cons31 = pi*pi*ecr*rhosn;
  const Real cons32 = pi/2.*ecr;
  const Real cons41 = pi*pi*ecr*rhow;
  const Real droplet_mass_25um = 4./3.*pi*rhow*Kokkos::pow(25.e-6,3.);
  const Real rn_dst1 = 0.258e-6, rn_dst2 = 0.717e-6, rn_dst3 = 1.576e-6, rn_dst4 = 3.026e-6;
  const Real qsmall = 1.e-18;
  const Real dcon = 25.e-6, mucon = 5.3;
  // gamma function values used repeatedly
  const Real gam_1pdi = Kokkos::tgamma(1.+di);
  const Real gam_1pds = Kokkos::tgamma(1.+ds);
  const Real gam_1pdg = Kokkos::tgamma(1.+dg);
  const Real gam_1pbr = Kokkos::tgamma(1.+br), gam_4pbr = Kokkos::tgamma(4.+br);
  const Real gam_1pbs = Kokkos::tgamma(1.+bs), gam_4pbs = Kokkos::tgamma(4.+bs);
  const Real gam_1pbg = Kokkos::tgamma(1.+bg), gam_4pbg = Kokkos::tgamma(4.+bg);
  const Real gam_bsp3 = Kokkos::tgamma(bs+3.);

  // parameters for scheme
  const Real omsm    = 0.99999;
  const Real zfacbuo = 0.5/(1.+0.5);
  const Real cwdrag  = 1.875*0.506;
  const Real retv    = 0.608;

  // Fortran (1-based) level indices
  const Int jb = jb_c + 1, jt = jt_c + 1;
  (void)jlcl_c;

  //------------------------------------------------------------------------------------------------
  // 1-based work arrays
  int iw = 0;
  auto W = [&]() -> Real* { Real* p = &ws(iw,0); ++iw; return p; };
  // inputs
  Real *su = W(), *qu = W(), *mu = W(), *du = W(), *eu = W(), *zf = W(), *pm = W();
  Real *te = W(), *qe = W(), *gamhat = W(), *cmel = W(), *cmei = W();
  // state / outputs
  Real *qc = W(), *qi = W(), *nc = W(), *ni = W(), *qcde = W(), *qide = W(), *qnide = W();
  Real *ncde = W(), *nide = W(), *nsde = W(), *qni = W(), *qr = W(), *ns = W(), *nr = W();
  Real *qg = W(), *ng = W(), *rprd = W(), *sprd = W(), *frz = W(), *wu = W();
  Real *lamc = W(), *pgam = W();
  // locals over levels
  Real *t = W(), *tu = W(), *p = W(), *rho = W(), *dz = W();
  Real *qcic = W(), *qiic = W(), *qniic = W(), *qric = W(), *qgic = W();
  Real *ncic = W(), *niic = W(), *nsic = W(), *nric = W(), *ngic = W();
  Real *mua = W(), *arn = W(), *asn = W(), *agn = W(), *ain = W();
  Real *th = W(), *qh = W(), *ph = W(), *zkine = W(), *zbuo = W(), *arcf = W();
  Real *lami = W(), *n0i = W(), *lams = W(), *n0s = W(), *lamg = W(), *n0g = W();
  Real *lamr = W(), *n0r = W(), *cdist1 = W();
  Real *ums = W(), *uns = W(), *umg = W(), *ung = W(), *umr = W(), *unr = W();
  // (iw <= zm_mphy_num_work is checked by the caller's allocation)

  for (Int k = 0; k <= pver+1; ++k) {
    for (int n = 0; n < iw; ++n) ws(n,k) = 0;
  }
  for (Int k = 1; k <= pver; ++k) {
    su[k] = su_c(k-1); qu[k] = qu_c(k-1); mu[k] = mu_c(k-1); du[k] = du_c(k-1);
    eu[k] = eu_c(k-1); pm[k] = pm_c(k-1); te[k] = te_c(k-1); qe[k] = qe_c(k-1);
    gamhat[k] = gamhat_c(k-1); cmel[k] = cmel_c(k-1); cmei[k] = cmei_c(k-1);
    lamc[k] = (mucon + 1.)/dcon;  // loc_microp_st%lambdadpcu
    pgam[k] = mucon;              // loc_microp_st%mudpcu
  }
  for (Int k = 1; k <= pver+1; ++k) zf[k] = zf_c(k-1);

  //------------------------------------------------------------------------------------------------
  // initialize multi-level fields
  for (Int k = 1; k <= pver; ++k) {
    tu[k] = su[k] - grav/cp*zf[k];
    t[k]  = su[k] - grav/cp*zf[k];
    p[k]  = 100.*pm[k];
  }
  for (Int k = 1; k <= pver; ++k) {
    Real rhoh;
    if (k == 1) {
      rhoh  = p[k]/(t[k]*rd);
      th[k] = te[k];
      qh[k] = qe[k];
      dz[k] = zf[k] - zf[k+1];
      ph[k] = p[k];
    } else {
      rhoh  = 0.5*(p[k]+p[k-1])/(t[k]*rd);
      th[k] = 0.5*(te[k]+te[k-1]);
      qh[k] = 0.5*(qe[k]+qe[k-1]);
      dz[k] = zf[k-1] - zf[k];
      ph[k] = 0.5*(p[k] + p[k-1]);
    }
    mua[k] = 1.496E-6*Kokkos::pow(t[k],1.5)/(t[k]+120.);
    rho[k] = rhoh;
    // air density adjustment for fallspeed parameters (Heymsfield and Bansemer 2006)
    arn[k] = ar*Kokkos::pow(rhosu/rho[k],0.54);
    asn[k] = as*Kokkos::pow(rhosu/rho[k],0.54);
    ain[k] = ai*Kokkos::pow(rhosu/rho[k],0.54);
    agn[k] = ag*Kokkos::pow(rhosu/rho[k],0.54);
  }

  // prescribed aerosol (see port notes above)
  const Real so4_num_c = so4_num_in;
  const Real dst_num_c = dst_num_in;
  const Real ntaerh = (ccn_num + so4_num_in + dst_num_in)*1.e6; // only used as a > 0 gate

  // skip microphysical calculations if no cloud water
  bool ltrue = false;
  for (Int k = 1; k <= pver; ++k) {
    if (qc[k] >= qsmall || qi[k] >= qsmall || cmel[k] >= qsmall || cmei[k] >= qsmall) ltrue = true;
  }

  if (ltrue) {

    Int kqc = 1, kqi = 1;
    bool lcbase = true, libase = true;

    // use 2 steps following Song and Zhang, 2011, J. Clim.
    const int iter = 2;

    for (int it = 1; it <= iter; ++it) {

      // initialize sub-step microphysical tendencies
      for (Int k = 1; k <= pver; ++k) {
        rprd[k] = 0; sprd[k] = 0; frz[k] = 0;
        qniic[k] = 0; qric[k] = 0; qgic[k] = 0;
        nsic[k] = 0; nric[k] = 0; ngic[k] = 0;
        qiic[k] = 0; qcic[k] = 0; niic[k] = 0; ncic[k] = 0;
      }

      for (Int k = pver; k >= msg+2; --k) {

        if (k > jt && k <= jb && eps0 > 0 && mu[k] > 0 && mu[k-1] > 0) {

          // initialize precip fallspeeds to zero
          if (it == 1) {
            ums[k] = 0; uns[k] = 0; umr[k] = 0; unr[k] = 0; umg[k] = 0; ung[k] = 0;
          }
          Real nnuccd = 0, npccn = 0;

          //------------------------------------------------------------------------------------
          // in-cloud values of cloud water/ice mixing ratios and number concentrations
          if (it == 1) {
            qcic[k] = qc[k]; qiic[k] = qi[k]; ncic[k] = nc[k]; niic[k] = ni[k];
            qniic[k] = qni[k]; qric[k] = qr[k]; nsic[k] = ns[k]; nric[k] = nr[k];
            qgic[k] = qg[k]; ngic[k] = ng[k];
          } else {
            if (k <= kqc) {
              qcic[k] = qc[k];
              ncic[k] = nc[k];
              // consider rain falling from above
              Real flxrm = 0, mvtrm = 0, flxrn = 0, mvtrn = 0;
              for (Int kk = k; kk >= jt+3; --kk) {
                if (qr[kk-1] > 0) {
                  flxrm += umr[kk-1]*qr[kk-1]*arcf[kk-1];
                  flxrn += unr[kk-1]*nr[kk-1]*arcf[kk-1];
                  mvtrm += umr[kk-1]*arcf[kk-1];
                  mvtrn += unr[kk-1]*arcf[kk-1];
                }
              }
              qric[k] = (mvtrm > 0) ? (qr[k]*mu[k]+flxrm)/(mu[k]+mvtrm) : qr[k];
              nric[k] = (mvtrn > 0) ? (nr[k]*mu[k]+flxrn)/(mu[k]+mvtrn) : nr[k];
            }
            if (k == kqc) {
              qcic[k] = qc[k-1];
              ncic[k] = nc[k-1];
            }
            if (k <= kqi) {
              qiic[k] = qi[k];
              niic[k] = ni[k];
              // consider snow falling from above
              Real flxsm = 0, mvtsm = 0, flxsn = 0, mvtsn = 0;
              for (Int kk = k; kk >= jt+3; --kk) {
                if (qni[kk-1] > 0) {
                  flxsm += ums[kk-1]*qni[kk-1]*arcf[kk-1];
                  mvtsm += ums[kk-1]*arcf[kk-1];
                  flxsn += uns[kk-1]*ns[kk-1]*arcf[kk-1];
                  mvtsn += uns[kk-1]*arcf[kk-1];
                }
              }
              qniic[k] = (mvtsm > 0) ? (qni[k]*mu[k]+flxsm)/(mu[k]+mvtsm) : qni[k];
              nsic[k]  = (mvtsn > 0) ? (ns[k]*mu[k]+flxsn)/(mu[k]+mvtsn)  : ns[k];
              // consider graupel falling from above
              Real flxgm = 0, mvtgm = 0, flxgn = 0, mvtgn = 0;
              for (Int kk = k; kk >= jt+3; --kk) {
                if (qg[kk-1] > 0) {
                  flxgm += umg[kk-1]*qg[kk-1]*arcf[kk-1];
                  mvtgm += umg[kk-1]*arcf[kk-1];
                  flxgn += ung[kk-1]*ng[kk-1]*arcf[kk-1];
                  mvtgn += ung[kk-1]*arcf[kk-1];
                }
              }
              qgic[k] = (mvtgm > 0) ? (qg[k]*mu[k]+flxgm)/(mu[k]+mvtgm) : qg[k];
              ngic[k] = (mvtgn > 0) ? (ng[k]*mu[k]+flxgn)/(mu[k]+mvtgn) : ng[k];
            }
            if (k == kqi) {
              qiic[k] = qi[k-1];
              niic[k] = ni[k-1];
            }
          }

          //------------------------------------------------------------------------------------
          // boundary condition for provisional cloud water
          if (cmel[k-1] > qsmall && lcbase && it == 1) {
            kqc = k;
            lcbase = false;
            qcic[k] = dz[k]*cmel[k-1]/(mu[k-1]+dz[k]*du[k-1]);
            ncic[k] = qcic[k]/(4./3.*pi*Kokkos::pow(25.e-6,3.)*rhow);
          }
          // boundary condition for provisional cloud ice
          if (qiic[k] > qsmall && libase && it == 1) {
            kqi = k;
            libase = false;
          } else if (cmei[k-1] > qsmall && cmei[k] < qsmall && k <= jb && libase && it == 1) {
            kqi = k;
            libase = false;
            qiic[k] = dz[k]*cmei[k-1]/(mu[k-1]+dz[k]*du[k-1]);
            niic[k] = qiic[k]/(4./3.*pi*Kokkos::pow(15.e-6,3.)*rhoi);
          }

          //------------------------------------------------------------------------------------
          // size distribution parameters based on in-cloud cloud water/ice
          // cloud ice
          if (qiic[k] >= qsmall) {
            niic[k] = Kokkos::min(niic[k],qiic[k]*1.e20);
            lami[k] = Kokkos::pow(gam_1pdi*ci*niic[k]/qiic[k],1./di);
            n0i[k]  = niic[k]*lami[k];
            const Real lammax = 1./10.e-6;
            const Real lammin = 1./(2.*dcs);
            if (lami[k] < lammin) {
              lami[k] = lammin;
              n0i[k]  = Kokkos::pow(lami[k],di+1.)*qiic[k]/(ci*gam_1pdi);
              niic[k] = n0i[k]/lami[k];
            } else if (lami[k] > lammax) {
              lami[k] = lammax;
              n0i[k]  = Kokkos::pow(lami[k],di+1.)*qiic[k]/(ci*gam_1pdi);
              niic[k] = n0i[k]/lami[k];
            }
          } else {
            lami[k] = 0;
            n0i[k]  = 0;
          }
          // cloud water
          if (qcic[k] >= qsmall) {
            ncic[k] = Kokkos::min(ncic[k],qcic[k]*1.e20);
            // pgam from fit to observations of martin et al. 1994
            pgam[k] = 0.0005714*(ncic[k]/1.e6*rho[k])+0.2714;
            pgam[k] = 1./(pgam[k]*pgam[k])-1.;
            pgam[k] = Kokkos::max(pgam[k],2.);
            pgam[k] = Kokkos::min(pgam[k],15.);
            lamc[k] = Kokkos::pow(pi/6.*rhow*ncic[k]*Kokkos::tgamma(pgam[k]+4.)/
                                  (qcic[k]*Kokkos::tgamma(pgam[k]+1.)),1./3.);
            const Real lammin = (pgam[k]+1.)/40.e-6;
            const Real lammax = (pgam[k]+1.)/1.e-6;
            if (lamc[k] < lammin) {
              lamc[k] = lammin;
              ncic[k] = 6.*Kokkos::pow(lamc[k],3.)*qcic[k]*Kokkos::tgamma(pgam[k]+1.)/
                        (pi*rhow*Kokkos::tgamma(pgam[k]+4.));
            } else if (lamc[k] > lammax) {
              lamc[k] = lammax;
              ncic[k] = 6.*Kokkos::pow(lamc[k],3.)*qcic[k]*Kokkos::tgamma(pgam[k]+1.)/
                        (pi*rhow*Kokkos::tgamma(pgam[k]+4.));
            }
            cdist1[k] = ncic[k]/Kokkos::tgamma(pgam[k]+1.);
          } else {
            lamc[k]   = 0;
            cdist1[k] = 0;
          }

          // boundary condition for cloud liquid water and ice
          if (kqc == k) { qc[k] = 0; nc[k] = 0; }
          if (kqi == k) { qi[k] = 0; ni[k] = 0; }

          //====================================================================================
          // microphysical process calculations
          //====================================================================================

          // autoconversion of cloud liquid water to rain (Khrouditnov and Kogan, 2000)
          Real prc, nprc, nprc1;
          if (qcic[k] >= 1.e-8) {
            prc   = auto_fac*30500.*Kokkos::pow(qcic[k],3.19)*Kokkos::pow(ncic[k]/1.e6*rho[k],-1.2);
            nprc1 = prc/(qcic[k]/ncic[k]);
            nprc  = prc * (1./droplet_mass_25um);
          } else {
            prc = 0; nprc = 0; nprc1 = 0;
          }

          // provisional rain at boundary estimated via autoconversion
          if (k == kqc && it == 1) {
            qric[k] = prc*dz[k]/0.55;
            nric[k] = nprc*dz[k]/0.55;
            qr[k] = 0;
            nr[k] = 0;
          }

          // autoconversion of cloud ice to snow (similar to Ferrier, 1994)
          Real prci, nprci;
          if (t[k] <= 273.15 && qiic[k] >= qsmall) {
            nprci = n0i[k]/(lami[k]*180.)*Kokkos::exp(-lami[k]*dcs);
            prci  = pi*rhoi*n0i[k]/(6.*180.)*
                    (dcs*dcs*dcs/lami[k]+3.*dcs*dcs/(lami[k]*lami[k])+
                     6.*dcs/Kokkos::pow(lami[k],3.)+6./Kokkos::pow(lami[k],4.))*Kokkos::exp(-lami[k]*dcs);
          } else {
            prci = 0; nprci = 0;
          }

          // provisional snow at boundary estimated via autoconversion
          if (k == kqi && it == 1) {
            qniic[k] = prci*dz[k]*0.25;
            nsic[k]  = nprci*dz[k]*0.25;
            qni[k] = 0;
            ns[k]  = 0;
          }

          // if precip mix ratio is zero so should number concentration
          if (qniic[k] < qsmall) { qniic[k] = 0; nsic[k] = 0; }
          if (qric[k]  < qsmall) { qric[k]  = 0; nric[k] = 0; }
          if (qgic[k]  < qsmall) { qgic[k]  = 0; ngic[k] = 0; }
          nric[k] = Kokkos::max(nric[k],0.);
          nsic[k] = Kokkos::max(nsic[k],0.);
          ngic[k] = Kokkos::max(ngic[k],0.);

          //------------------------------------------------------------------------------------
          // size distribution parameters for precip
          // rain
          if (qric[k] >= qsmall) {
            lamr[k] = Kokkos::pow(pi*rhow*nric[k]/qric[k],1./3.);
            n0r[k]  = nric[k]*lamr[k];
            const Real lammax = 1./150.e-6;
            const Real lammin = 1./3000.e-6;
            if (lamr[k] < lammin) {
              lamr[k] = lammin;
              n0r[k]  = Kokkos::pow(lamr[k],4.)*qric[k]/(pi*rhow);
              nric[k] = n0r[k]/lamr[k];
            } else if (lamr[k] > lammax) {
              lamr[k] = lammax;
              n0r[k]  = Kokkos::pow(lamr[k],4.)*qric[k]/(pi*rhow);
              nric[k] = n0r[k]/lamr[k];
            }
            // provisional rain number and mass weighted mean fallspeed (m/s)
            unr[k] = Kokkos::min(arn[k]*gam_1pbr/Kokkos::pow(lamr[k],br),10.);
            umr[k] = Kokkos::min(arn[k]*gam_4pbr/(6.*Kokkos::pow(lamr[k],br)),10.);
          } else {
            lamr[k] = 0; n0r[k] = 0; umr[k] = 0; unr[k] = 0;
          }
          // snow
          if (qniic[k] >= qsmall) {
            lams[k] = Kokkos::pow(gam_1pds*cs*nsic[k]/qniic[k],1./ds);
            n0s[k]  = nsic[k]*lams[k];
            const Real lammax = 1./dcs;
            const Real lammin = 1./5000.e-6;
            if (lams[k] < lammin) {
              lams[k] = lammin;
              n0s[k]  = Kokkos::pow(lams[k],4.)*qniic[k]/(cs*gam_1pds);
              nsic[k] = n0s[k]/lams[k];
            } else if (lams[k] > lammax) {
              lams[k] = lammax;
              n0s[k]  = Kokkos::pow(lams[k],4.)*qniic[k]/(cs*gam_1pds);
              nsic[k] = n0s[k]/lams[k];
            }
            const Real dum = Kokkos::pow(rhosu/rho[k],0.54);
            ums[k] = Kokkos::min(asn[k]*gam_4pbs/(6.*Kokkos::pow(lams[k],bs)),1.2*dum);
            uns[k] = Kokkos::min(asn[k]*gam_1pbs/Kokkos::pow(lams[k],bs),1.2*dum);
          } else {
            lams[k] = 0; n0s[k] = 0; ums[k] = 0; uns[k] = 0;
          }
          // graupel
          if (qgic[k] >= qsmall) {
            lamg[k] = Kokkos::pow(gam_1pdg*cg*ngic[k]/qgic[k],1./dg);
            n0g[k]  = ngic[k]*lamg[k];
            const Real lammax = 1./20.e-6;
            const Real lammin = 1./5000.e-6;
            if (lamg[k] < lammin) {
              lamg[k] = lammin;
              n0g[k]  = Kokkos::pow(lamg[k],4.)*qgic[k]/(gam_1pdg*cg);
              ngic[k] = n0g[k]/lamg[k];
            } else if (lamg[k] > lammax) {
              lamg[k] = lammax;
              n0g[k]  = Kokkos::pow(lamg[k],4.)*qgic[k]/(gam_1pdg*cg);
              ngic[k] = n0g[k]/lamg[k];
            }
            const Real dum = Kokkos::pow(rhosu/rho[k],0.54);
            umg[k] = Kokkos::min(agn[k]*gam_4pbg/(6.*Kokkos::pow(lamg[k],bg)),20.*dum);
            ung[k] = Kokkos::min(agn[k]*gam_1pbg/Kokkos::pow(lamg[k],bg),20.*dum);
          } else {
            lamg[k] = 0; n0g[k] = 0; umg[k] = 0; ung[k] = 0;
          }

          //------------------------------------------------------------------------------------
          // snow self-aggregation from passarelli, 1978, used by Reisner(1998,Eq.A.35)
          Real nsagg;
          if (qniic[k] >= qsmall && t[k] <= 273.15) {
            nsagg = -1108.*asn[k]*Eii*
                    Kokkos::pow(pi,(1.-bs)/3.)*Kokkos::pow(rhosn,(-2.-bs)/3.)*Kokkos::pow(rho[k],(2.+bs)/3.)*
                    Kokkos::pow(qniic[k],(2.+bs)/3.)*Kokkos::pow(nsic[k]*rho[k],(4.-bs)/3.)/
                    (4.*720.*rho[k]);
          } else {
            nsagg = 0;
          }

          // accretion of cloud droplets onto snow
          Real psacws, npsacws;
          if (qniic[k] >= qsmall && t[k] <= 273.15 && qcic[k] >= qsmall) {
            const Real dc0 = (pgam[k]+1.)/lamc[k];
            const Real ds0 = 1./lams[k];
            const Real dum = dc0*dc0*uns[k]*rhow/(9.*mua[k]*ds0);
            Real eci = dum*dum/((dum+0.4)*(dum+0.4));
            eci = Kokkos::max(eci,0.);
            eci = Kokkos::min(eci,1.);
            psacws  = pi/4.*asn[k]*qcic[k]*rho[k]*n0s[k]*eci*gam_bsp3/Kokkos::pow(lams[k],bs+3.);
            npsacws = pi/4.*asn[k]*ncic[k]*rho[k]*n0s[k]*eci*gam_bsp3/Kokkos::pow(lams[k],bs+3.);
          } else {
            psacws = 0; npsacws = 0;
          }

          // secondary ice production due to accretion of droplets by snow (Hallet-Mossop)
          Real ni_secp, nsacwi, msacwi;
          if ((t[k] < 270.16) && (t[k] >= 268.16)) {
            ni_secp = 3.5e8*(270.16-t[k])/2.0*psacws;
            nsacwi  = ni_secp;
            msacwi  = Kokkos::min(ni_secp*mi0,psacws);
          } else if ((t[k] < 268.16) && (t[k] >= 265.16)) {
            ni_secp = 3.5e8*(t[k]-265.16)/3.0*psacws;
            nsacwi  = ni_secp;
            msacwi  = Kokkos::min(ni_secp*mi0,psacws);
          } else {
            ni_secp = 0; nsacwi = 0; msacwi = 0;
          }
          psacws = Kokkos::max(0.0,psacws-ni_secp*mi0);

          // conversion of rimed cloud water onto snow to graupel/hail
          Real pgsacw, nscng;
          if (psacws > 0 && qniic[k] >= 0.1e-3 && qcic[k] >= 0.5e-3) {
            const Real dt = dz[k]/ums[k];
            pgsacw = Kokkos::min(psacws,cons17*dt*n0s[k]*qcic[k]*qcic[k]*
                            asn[k]*asn[k]*rho[k]/Kokkos::pow(lams[k],2.*bs+2.));
            const Real dum = Kokkos::max(rhosn/(rhog-rhosn)*pgsacw,0.);
            nscng  = dum/mg0;
            psacws = psacws - pgsacw;
          } else {
            pgsacw = 0; nscng = 0;
          }

          // cloud ice collecting droplets
          Real psacwi, npsacwi;
          if (qiic[k] >= 1.e-8 && qcic[k] >= qsmall) {
            if (1./lami[k] >= 100.e-6) {
              psacwi  = cons16*ain[k]*qcic[k]*rho[k]*n0i[k]/Kokkos::pow(lami[k],bi+3.);
              npsacwi = cons16*ain[k]*ncic[k]*rho[k]*n0i[k]/Kokkos::pow(lami[k],bi+3.);
            } else {
              psacwi = 0; npsacwi = 0;
            }
          } else {
            psacwi = 0; npsacwi = 0;
          }

          // collection of cloud water by graupel
          Real psacwg, npsacwg;
          if (qgic[k] >= 1.e-8 && qcic[k] >= qsmall && t[k] <= 273.15) {
            psacwg  = cons14*agn[k]*qcic[k]*rho[k]*n0g[k]/Kokkos::pow(lamg[k],bg+3.);
            npsacwg = cons14*agn[k]*ncic[k]*rho[k]*n0g[k]/Kokkos::pow(lamg[k],bg+3.);
          } else {
            psacwg = 0; npsacwg = 0;
          }

          // accretion of rain water by snow (ikawa and saito, 1991)
          Real pracs, npracs, psacr;
          if (qric[k] >= 1.e-8 && qniic[k] >= 1.e-8 && t[k] <= 273.15) {
            pracs = pi*pi*ecr*Kokkos::pow(Kokkos::pow(1.2*umr[k]-0.95*ums[k],2.)+
                    0.08*ums[k]*umr[k],0.5)*rhow*rho[k]*n0r[k]*n0s[k]*
                    (5./(Kokkos::pow(lamr[k],6.)*lams[k])+
                     2./(Kokkos::pow(lamr[k],5.)*Kokkos::pow(lams[k],2.))+
                     0.5/(Kokkos::pow(lamr[k],4.)*Kokkos::pow(lams[k],3.)));
            npracs = pi/2.*rho[k]*ecr*Kokkos::pow(1.7*Kokkos::pow(unr[k]-uns[k],2.)+
                     0.3*unr[k]*uns[k],0.5)*n0r[k]*n0s[k]*
                     (1./(Kokkos::pow(lamr[k],3.)*lams[k])+
                      1./(Kokkos::pow(lamr[k],2.)*Kokkos::pow(lams[k],2.))+
                      1./(lamr[k]*Kokkos::pow(lams[k],3.)));
            // collection of snow by rain - needed for graupel conversion calculations
            if (qniic[k] >= 0.1e-3 && qric[k] >= 0.1e-3) {
              psacr = cons31*Kokkos::pow(Kokkos::pow(1.2*umr[k]-0.95*ums[k],2.)+
                      0.08*ums[k]*umr[k],0.5)*rho[k]*n0r[k]*n0s[k]/Kokkos::pow(lams[k],3.)*
                      (5./(Kokkos::pow(lams[k],3.)*lamr[k])+
                       2./(Kokkos::pow(lams[k],2.)*Kokkos::pow(lamr[k],2.))+
                       0.5/(lams[k]*Kokkos::pow(lamr[k],3.)));
            } else {
              psacr = 0;
            }
          } else {
            pracs = 0; npracs = 0; psacr = 0;
          }

          // conversion of rimed rainwater onto snow converted to graupel
          Real pgracs, ngracs;
          if (pracs > 0 && qniic[k] >= 0.1e-3 && qric[k] >= 0.1e-3) {
            Real dum = cons18*Kokkos::pow(4./lams[k],3.)*Kokkos::pow(4./lams[k],3.)
                       /(cons18*Kokkos::pow(4./lams[k],3.)*Kokkos::pow(4./lams[k],3.)+
                         cons19*Kokkos::pow(4./lamr[k],3.)*Kokkos::pow(4./lamr[k],3.));
            dum = Kokkos::min(dum,1.);
            dum = Kokkos::max(dum,0.);
            pgracs = (1.-dum)*pracs;
            ngracs = (1.-dum)*npracs;
            pracs  = pracs - pgracs;
            npracs = npracs - ngracs;
            psacr  = psacr*(1.-dum);
          } else {
            pgracs = 0; ngracs = 0;
          }

          // collection of rainwater by graupel (ikawa and saito 1990)
          Real pracg, npracg;
          if (qric[k] >= 1.e-8 && qgic[k] >= 1.e-8) {
            pracg = cons41*Kokkos::pow(Kokkos::pow(1.2*umr[k]-0.95*umg[k],2.)+
                    0.08*umg[k]*umr[k],0.5)*rho[k]*n0r[k]*n0g[k]/Kokkos::pow(lamr[k],3.)*
                    (5./(Kokkos::pow(lamr[k],3.)*lamg[k])+
                     2./(Kokkos::pow(lamr[k],2.)*Kokkos::pow(lamg[k],2.))+
                     0.5/(lamr[k]*Kokkos::pow(lamg[k],3.)));
            npracg = cons32*rho[k]*Kokkos::pow(1.7*Kokkos::pow(unr[k]-ung[k],2.)+
                     0.3*unr[k]*ung[k],0.5)*n0r[k]*n0g[k]*
                     (1./(Kokkos::pow(lamr[k],3.)*lamg[k])+
                      1./(Kokkos::pow(lamr[k],2.)*Kokkos::pow(lamg[k],2.))+
                      1./(lamr[k]*Kokkos::pow(lamg[k],3.)));
          } else {
            pracg = 0; npracg = 0;
          }

          // rime-splintering - graupel (hallet-mossop 1974)
          Real fmult = 0, nmultg = 0, qmultg = 0, nmultrg = 0, qmultrg = 0;
          if (qgic[k] >= 0.1e-3) {
            if (qcic[k] >= 0.5e-3 || qric[k] >= 0.1e-3) {
              if (psacwg > 0 || pracg > 0) {
                if ((t[k] < 270.16) && (t[k] >= 265.16)) {
                  if ((t[k] < 270.16) && (t[k] >= 268.16)) fmult = (270.16-t[k])/2.;
                  if (t[k] >= 265.16 && t[k] < 268.16)     fmult = (t[k]-265.16)/3.;
                  // splintering from droplets accreted onto graupel
                  if (psacwg > 0) {
                    nmultg = 35.e4*psacwg*fmult;
                    qmultg = nmultg*mmult;
                    qmultg = Kokkos::min(qmultg,psacwg);
                    psacwg = psacwg-qmultg;
                  }
                  // riming and splintering from accreted raindrops
                  if (pracg > 0) {
                    nmultrg = 35.e4*pracg*fmult;
                    qmultrg = nmultrg*mmult;
                    qmultrg = Kokkos::min(qmultrg,pracg);
                    pracg   = pracg-qmultrg;
                  }
                }
              }
            }
          }

          // heterogeneous freezing of rain drops (Bigg, 1953)
          Real mnuccr, nnuccr;
          if (t[k] < 269.15 && qric[k] >= qsmall) {
            mnuccr = 20.*pi*pi*rhow*nric[k]*bimm*(Kokkos::exp(aimm*(273.15-t[k]))-1.)
                     /Kokkos::pow(lamr[k],3.)/Kokkos::pow(lamr[k],3.);
            nnuccr = pi*nric[k]*bimm*(Kokkos::exp(aimm*(273.15-t[k]))-1.)/Kokkos::pow(lamr[k],3.);
          } else {
            mnuccr = 0; nnuccr = 0;
          }

          // accretion of cloud liquid water by rain (Khrouditnov and Kogan, 2000)
          Real pra, npra;
          if (qric[k] >= qsmall && qcic[k] >= qsmall) {
            pra  = accr_fac*67.*Kokkos::pow(qcic[k]*qric[k],1.15);
            npra = pra/(qcic[k]/ncic[k]);
          } else {
            pra = 0; npra = 0;
          }

          // self-collection of rain drops (Beheng, 1994)
          const Real nragg = (qric[k] >= qsmall) ? -8.*nric[k]*qric[k]*rho[k] : 0.;

          // accretion of cloud ice by snow
          Real prai, nprai;
          if (qniic[k] >= qsmall && qiic[k] >= qsmall && t[k] <= 273.15) {
            prai  = pi/4.*asn[k]*qiic[k]*rho[k]*n0s[k]*Eii*gam_bsp3/Kokkos::pow(lams[k],bs+3.);
            nprai = pi/4.*asn[k]*niic[k]*rho[k]*n0s[k]*Eii*gam_bsp3/Kokkos::pow(lams[k],bs+3.);
          } else {
            prai = 0; nprai = 0;
          }

          // collision of rain and ice to produce snow or graupel (reisner et al. 1998)
          Real niacr = 0, piacr = 0, praci = 0, niacrs = 0, piacrs = 0, pracis = 0;
          if (qric[k] >= 1.e-8 && qiic[k] >= 1.e-8 && t[k] <= 273.15) {
            if (qric[k] >= 0.1e-3) {
              niacr = cons24*niic[k]*n0r[k]*arn[k]/Kokkos::pow(lamr[k],br+3.)*rho[k];
              piacr = cons25*niic[k]*n0r[k]*arn[k]/Kokkos::pow(lamr[k],br+3.)/Kokkos::pow(lamr[k],3.)*rho[k];
              praci = cons24*qiic[k]*n0r[k]*arn[k]/Kokkos::pow(lamr[k],br+3.)*rho[k];
            } else {
              niacrs = cons24*niic[k]*n0r[k]*arn[k]/Kokkos::pow(lamr[k],br+3.)*rho[k];
              piacrs = cons25*niic[k]*n0r[k]*arn[k]/Kokkos::pow(lamr[k],br+3.)/Kokkos::pow(lamr[k],3.)*rho[k];
              pracis = cons24*qiic[k]*n0r[k]*arn[k]/Kokkos::pow(lamr[k],br+3.)*rho[k];
            }
          }

          // fallout term
          Real prf  = -umr[k]*qric[k]/dz[k];
          Real pnrf = -unr[k]*nric[k]/dz[k];
          Real psf  = -ums[k]*qniic[k]/dz[k];
          Real pnsf = -uns[k]*nsic[k]/dz[k];
          Real pgf  = -umg[k]*qgic[k]/dz[k];
          Real pngf = -ung[k]*ngic[k]/dz[k];

          //------------------------------------------------------------------------------------
          // vertical velocity in cumulus updraft
          if (k == jb) {
            zkine[jb] = 0.5;
            wu[jb]    = 1.;
            zbuo[jb]  = (tu[jb]*(1.+retv*qu[jb]) - th[jb]*(1.+retv*qh[jb]))/(th[jb]*(1.+retv*qh[jb]));
          } else {
            // ECMWF formula
            const Real zbc = tu[k]*(1.+retv*qu[k]-qr[k]-qni[k]-qi[k]-qc[k]);
            const Real zbe = th[k]*(1.+retv*qh[k]);
            zbuo[k] = (zbc-zbe)/zbe;
            const Real zbuoc  = (zbuo[k]+zbuo[k+1])*0.5;
            const Real zdkbuo = dz[k+1]*grav*zfacbuo*zbuoc;
            const Real zdken  = Kokkos::min(.99,(1.+cwdrag)*Kokkos::max(du[k],eu[k])*dz[k+1]/Kokkos::max(1.e-10,mu[k+1]));
            zkine[k] = (zkine[k+1]*(1.-zdken)+zdkbuo)/(1.+zdken);
            wu[k] = Kokkos::min(15.,Kokkos::sqrt(2.*Kokkos::max(0.1,zkine[k])));
          }
          arcf[k] = mu[k]/wu[k];

          //------------------------------------------------------------------------------------
          // droplet activation - prescribed activated number (replaces actdrop_mam_calc)
          Real dum2l;
          if (qcic[k] >= qsmall) {
            dum2l = ccn_num*1.e6;  // [#/m3], same units as nlsrc in the modal branch
          } else {
            dum2l = 0;
          }
          // droplet activation rate
          if (qcic[k] >= qsmall && t[k] > 238.15 && k > jt+2) {
            // assume aerosols already activated are equal number of existing droplets
            if (k == kqc) {
              npccn = dum2l/deltat;
            } else {
              npccn = (dum2l-ncic[k])/deltat;
            }
            npccn = Kokkos::max(0.,npccn);
          } else {
            npccn = 0;
          }

          //------------------------------------------------------------------------------------
          // ice nucleation
          const Real es  = goffgratch_svp_water(t[k]); // over water in mixed clouds
          const Real esi = goffgratch_svp_ice(t[k]);   // over ice
          const Real relhum = 1.0;
          Real dum2i;
          Real dst_num = 0, soot_num = 0, so4_num = 0;
          if (t[k] < tmelt) {
            dst_num = dst_num_c;
            so4_num = so4_num_c;
            soot_num = 0; // soot nucleation is turned off
            dum2i = 0;
            if (wu[k] < 4.0) {
              dum2i = zm_mphy_nucleati_conv(wu[k], t[k], relhum, qcic[k], rho[k], so4_num, dst_num, soot_num);
            }
          } else {
            dum2i = 0;
          }

          // ice nucleation if activated nuclei exist at t<0C
          Real mnuccd;
          if (dum2i > 0 && t[k] < tmelt && relhum*es/esi > 1.05 && k > jt+1) {
            if (k == kqi) {
              nnuccd = dum2i/deltat;
            } else {
              nnuccd = (dum2i-niic[k])/deltat;
            }
            nnuccd = Kokkos::max(nnuccd,0.);
            mnuccd = nnuccd * mi0;
          } else {
            nnuccd = 0;
            mnuccd = 0;
          }
          (void)mnuccd;

          //------------------------------------------------------------------------------------
          // Bergeron process - Rotstayn et al.(2000)
          Real prb, nprb;
          if (t[k] <= 273.15 && t[k] > 233.15 && qiic[k] > 0.5e-6 && qcic[k] > qsmall) {
            const Real a_prime = Ls_b*(Ls_b/(Rv_b*t[k])-1.)/(Ka_b*t[k]);
            const Real b_prime = Rv_b*t[k]*ph[k]/(2.21*esi);
            // plate
            const Real cpvd = 65.2*Kokkos::pow(niic[k],0.5)*(es-esi)/((a_prime+b_prime)*esi);
            const Real dqi  = Kokkos::max(0.,Kokkos::pow(0.5*cpvd*deltat+Kokkos::pow(qiic[k],0.5),2.)-qiic[k]);
            prb  = Kokkos::min(qcic[k],dqi)/deltat;
            nprb = prb/(qcic[k]/ncic[k]);
          } else {
            prb = 0; nprb = 0;
          }

          //------------------------------------------------------------------------------------
          // heterogeneous freezing of cloud water (-5C < T < -35C)
          Real mnuccc, nnuccc, mnucct, nnucct;
          if (qcic[k] >= qsmall && ncic[k] > 0 && ntaerh > 0 && t[k] <= 268.15 && t[k] > 238.15) {
            // immersion freezing (Bigg, 1953)
            mnuccc = pi*pi/36.*rhow*cdist1[k]*Kokkos::tgamma(7.+pgam[k])*
                     bimm*(Kokkos::exp(aimm*(273.15-t[k]))-1.)/
                     Kokkos::pow(lamc[k],3.)/Kokkos::pow(lamc[k],3.);
            nnuccc = pi/6.*cdist1[k]*Kokkos::tgamma(pgam[k]+4.)
                     *bimm*(Kokkos::exp(aimm*(273.15-t[k]))-1.)/Kokkos::pow(lamc[k],3.);

            // contact freezing (Young, 1974) with hooks into dust
            const Real tcnt = Kokkos::pow(270.16-t[k],1.3);
            const Real viscosity = 1.8e-5*Kokkos::pow(t[k]/298.0,0.85);  // Viscosity (kg/m/s)
            const Real mfp = 2.0*viscosity/(ph[k]                           // Mean free path (m)
                             *Kokkos::sqrt(8.0*28.96e-3/(pi*8.314409*t[k])));
            const Real slip1 = 1.0+(mfp/rn_dst1)*(1.257+(0.4*Kokkos::exp(-(1.1*rn_dst1/mfp))));
            const Real slip2 = 1.0+(mfp/rn_dst2)*(1.257+(0.4*Kokkos::exp(-(1.1*rn_dst2/mfp))));
            const Real slip3 = 1.0+(mfp/rn_dst3)*(1.257+(0.4*Kokkos::exp(-(1.1*rn_dst3/mfp))));
            const Real slip4 = 1.0+(mfp/rn_dst4)*(1.257+(0.4*Kokkos::exp(-(1.1*rn_dst4/mfp))));
            const Real dfaer1 = 1.381e-23*t[k]*slip1/(6.*pi*viscosity*rn_dst1);  // aerosol diffusivity (m2/s)
            const Real dfaer2 = 1.381e-23*t[k]*slip2/(6.*pi*viscosity*rn_dst2);
            const Real dfaer3 = 1.381e-23*t[k]*slip3/(6.*pi*viscosity*rn_dst3);
            const Real dfaer4 = 1.381e-23*t[k]*slip4/(6.*pi*viscosity*rn_dst4);
            const Real nacon1 = 0, nacon2 = 0, nacon4 = 0;
            // modal aerosols: use size '3' for dust coarse mode
            const Real nacon3 = (dst_num > 0) ? dst_num*tcnt*1.0e6 : 0.;
            mnucct = (dfaer1*nacon1+dfaer2*nacon2+dfaer3*nacon3+dfaer4*nacon4)*pi*pi/3.*rhow*
                     cdist1[k]*Kokkos::tgamma(pgam[k]+5.)/Kokkos::pow(lamc[k],4.);
            nnucct = (dfaer1*nacon1+dfaer2*nacon2+dfaer3*nacon3+dfaer4*nacon4)*2.*pi*
                     cdist1[k]*Kokkos::tgamma(pgam[k]+2.)/lamc[k];
          } else {
            mnuccc = 0; nnuccc = 0; mnucct = 0; nnucct = 0;
          }

          // freeze cloud liquid water homogeneously at -40 C
          Real fholm = 0, fholn = 0;
          if (t[k] < 233.15 && qc[k] > 0) {
            Real dum = xlf/cp*qc[k];
            if (t[k]+dum > 233.15) {
              dum = -(t[k]-233.15)*cp/xlf;
              dum = dum/qc[k];
              dum = Kokkos::max(0.,dum);
              dum = Kokkos::min(1.,dum);
            } else {
              dum = 1.;
            }
            fholm = mu[k]*dum*qc[k];
            fholn = mu[k]*dum*nc[k];
          }

          //====================================================================================
          // conservation to ensure no negative values of cloud water/precipitation
          //====================================================================================
          const Real mtime  = deltat/900.;
          const Real mtimec = deltat/900.;
          Real ratio, dum;

          // conservation of qc
          const Real qce = mu[k]*qc[k]-fholm +dz[k]*cmel[k-1];
          dum = arcf[k]*(pra+prc+prb+mnuccc+mnucct+msacwi+psacws+psacwg+pgsacw+qmultg+psacwi)*dz[k];
          if (qce < 0) {
            prc = 0; pra = 0; prb = 0; mnuccc = 0; mnucct = 0; msacwi = 0;
            psacws = 0; psacwg = 0; pgsacw = 0; qmultg = 0; psacwi = 0;
          } else if (dum > qce) {
            ratio = qce/dum*omsm;
            prc *= ratio; pra *= ratio; prb *= ratio; mnuccc *= ratio; mnucct *= ratio;
            msacwi *= ratio; psacws *= ratio; psacwg *= ratio; pgsacw *= ratio;
            qmultg *= ratio; psacwi *= ratio;
          }

          // conservation of nc
          const Real nce = mu[k]*nc[k]-fholn + (arcf[k]*npccn*mtimec)*dz[k];
          dum = arcf[k]*dz[k]*(nprc1+npra+nnuccc+nnucct+npsacws+nprb+npsacwg+npsacwi);
          if (nce < 0) {
            nprc1 = 0; npra = 0; nnuccc = 0; nnucct = 0; npsacws = 0; nprb = 0;
            npsacwg = 0; npsacwi = 0;
          } else if (dum > nce) {
            ratio = nce/dum*omsm;
            nprc1 *= ratio; npra *= ratio; nnuccc *= ratio; nnucct *= ratio;
            npsacws *= ratio; nprb *= ratio; npsacwg *= ratio; npsacwi *= ratio;
          }

          // conservation of qr
          const Real qre = mu[k]*qr[k]+dz[k]*(pra+prc)*arcf[k];
          dum = arcf[k]*dz[k]*(pracs+mnuccr-prf+pracg+pgracs+piacr+piacrs+qmultrg);
          if (qre < 0) {
            prf = 0; pracs = 0; mnuccr = 0; pracg = 0; pgracs = 0; piacr = 0; piacrs = 0; qmultrg = 0;
          } else if (dum > qre) {
            ratio = qre/dum*omsm;
            prf *= ratio; pracs *= ratio; mnuccr *= ratio; pracg *= ratio;
            pgracs *= ratio; piacr *= ratio; piacrs *= ratio; qmultrg *= ratio;
          }

          if (k-1 == jt+1) {
            dum = pra+prc-pracs-mnuccr-pracg-pgracs-piacr-piacrs-qmultrg;
            if (dum < 0) {
              if (mnuccr > 0) {
                mnuccr = Kokkos::max(mnuccr+dum/omsm, 0.);
              } else {
                pracg  = Kokkos::max(pracg+dum/omsm, 0.);
              }
            }
          }

          // conservation of nr
          Real nsagg_l = nsagg;
          Real nragg_l = nragg;
          const Real nre = mu[k]*nr[k] + nprc*arcf[k]*dz[k];
          dum = arcf[k]*dz[k]*(npracs+nnuccr-nragg_l-pnrf+niacr+niacrs+npracg-ngracs);
          if (nre < 0) {
            npracs = 0; nnuccr = 0; nragg_l = 0; pnrf = 0; niacr = 0; niacrs = 0; npracg = 0; ngracs = 0;
          } else if (dum > nre) {
            ratio = nre/dum*omsm;
            npracs *= ratio; nnuccr *= ratio; nragg_l *= ratio; pnrf *= ratio;
            niacr *= ratio; niacrs *= ratio; npracg *= ratio; ngracs *= ratio;
          }

          // conservation of qi
          const Real qie = mu[k]*qi[k]+fholm +dz[k]*(cmei[k-1] +
                           (mnuccc+mnucct+msacwi+prb+qmultg+qmultrg+psacwi)*arcf[k]);
          dum = arcf[k]*(prci+prai+praci+pracis)*dz[k];
          if (qie < 0) {
            prci = 0; prai = 0; praci = 0; pracis = 0;
          } else if (dum > qie) {
            ratio = qie/dum*omsm;
            prci *= ratio; prai *= ratio; praci *= ratio; pracis *= ratio;
          }

          // conservation of ni
          const Real nie = mu[k]*ni[k]+fholn +dz[k]*(nnuccd*mtime*arcf[k]
                           +(nnuccc+nnucct+nmultg+nmultrg)*arcf[k]);
          dum = arcf[k]*dz[k]*(-nsacwi+nprci+nprai+niacr+niacrs);
          if (nie < 0) {
            nsacwi = 0; nprci = 0; nprai = 0; niacr = 0; niacrs = 0;
          } else if (dum > nie) {
            ratio = nie/dum*omsm;
            nsacwi *= ratio; nprci *= ratio; nprai *= ratio; niacr *= ratio; niacrs *= ratio;
          }

          // conservation of qni
          const Real qnie = mu[k]*qni[k]+dz[k]*((prai+psacws+prci+pracs+piacrs+pracis)*arcf[k]);
          dum = arcf[k]*dz[k]*(-psf+psacr);
          if (qnie < 0) {
            psf = 0; psacr = 0;
          } else if (dum > qnie) {
            ratio = qnie/dum*omsm;
            psf *= ratio; psacr *= ratio;
          }

          // conservation of ns
          const Real nse = mu[k]*ns[k]+dz[k]*(nprci+niacrs)*arcf[k];
          dum = arcf[k]*dz[k]*(-nsagg_l-pnsf+nscng+ngracs);
          if (nse < 0) {
            nsagg_l = 0; pnsf = 0; nscng = 0; ngracs = 0;
          } else if (dum > nse) {
            ratio = nse/dum*omsm;
            nsagg_l *= ratio; pnsf *= ratio; nscng *= ratio; ngracs *= ratio;
          }

          // conservation of qg
          const Real qge = mu[k]*qg[k]+dz[k]*(pracg+psacwg+pgsacw+pgracs+mnuccr+piacr+praci+psacr)*arcf[k];
          dum = arcf[k]*dz[k]*(-pgf);
          if (qge < 0) {
            pgf = 0;
          } else if (dum > qge) {
            ratio = qge/dum*omsm;
            pgf *= ratio;
          }

          // conservation of ng
          const Real nge = mu[k]*ng[k]+dz[k]*(nscng+ngracs+nnuccr+niacr)*arcf[k];
          dum = arcf[k]*dz[k]*(-pngf);
          if (nge < 0) {
            pngf = 0;
          } else if (dum > nge) {
            ratio = nge/dum*omsm;
            pngf *= ratio;
          }

          //====================================================================================
          // tendencies due to microphysical conversion processes
          //====================================================================================
          Real qctend = 0, qitend = 0, qrtend = 0, qnitend = 0, qgtend = 0;
          Real nctend = 0, nitend = 0, nstend = 0, nrtend = 0, ngtend = 0;
          Real fhmlm_km1 = 0;  // fhmlm(i,k-1)
          if (k <= kqc) {
            qctend = (-pra-prc-prb-mnuccc-mnucct-msacwi-psacws)-psacwg-pgsacw-qmultg-psacwi;
            qitend = (prb+mnuccc+mnucct+msacwi-prci-prai)-praci-pracis+qmultg+qmultrg+psacwi;
            qrtend = pra+prc-pracs-mnuccr-pracg-pgracs-piacr-piacrs-qmultrg;
            qnitend = (prai+psacws+prci)+pracs-psacr+piacrs+pracis;
            qgtend = (pracg+psacwg+pgsacw+pgracs+mnuccr+piacr+praci+psacr);
            if ((qnitend+qrtend+qgtend) < 0) {
              dum = (qnitend+qrtend+qgtend)/omsm;
              qrtend  = qrtend - dum;
              qmultrg = qmultrg + dum;
              qitend  = qitend + dum;
            }
            // multiply activation/nucleation by mtime to account for fast timescale
            nctend = npccn*mtimec+(-nnuccc-nnucct-npsacws-npra-nprc1-nprb-npsacwg-npsacwi);
            nitend = nnuccd*mtime+(nnuccc+nnucct+nsacwi-nprci-nprai)-niacr-niacrs+nmultg+nmultrg;
            nstend = nsagg_l+nprci-nscng-ngracs+niacrs;
            nrtend = nprc+(-npracs-nnuccr+nragg_l)-niacr-niacrs-npracg-ngracs;
            ngtend = (nscng+ngracs+nnuccr+niacr);
            fhmlm_km1 = -fholm/dz[k];
          }

          //====================================================================================
          // vertical integration
          //====================================================================================
          // graupel
          if (k <= kqi) {
            qg[k-1] = 1./mu[k-1]*(mu[k]*qg[k]+dz[k]*(qgtend+pgf)*arcf[k]);
            ng[k-1] = 1./mu[k-1]*(mu[k]*ng[k]+dz[k]*(ngtend+pngf)*arcf[k]);
            ng[k-1] = Kokkos::max(ng[k-1],0.);
          } else {
            qg[k-1] = 0;
            ng[k-1] = 0;
          }
          if (qg[k-1] <= 0) { qg[k-1] = 0; ng[k-1] = 0; }

          // snow
          if (k <= kqi) {
            qni[k-1] = 1./(mu[k-1]+dz[k]*du[k-1])*(mu[k]*qni[k]+dz[k]*(qnitend+psf)*arcf[k]);
            ns[k-1]  = 1./(mu[k-1]+dz[k]*du[k-1])*(mu[k]*ns[k]+dz[k]*(nstend+pnsf)*arcf[k]);
            ns[k-1]  = Kokkos::max(ns[k-1],0.);
            qnide[k] = qni[k-1];
            nsde[k]  = ns[k-1];
          } else {
            qni[k-1] = 0;
            ns[k-1]  = 0;
          }
          Real dsfm_km1 = -du[k-1]*qnide[k];
          Real dsfn_km1 = -du[k-1]*nsde[k];
          (void)dsfn_km1;
          if (qni[k-1] <= 0) { qni[k-1] = 0; ns[k-1] = 0; }

          // rain
          if (k <= kqc) {
            qr[k-1] = 1./mu[k-1]*(mu[k]*qr[k]+dz[k]*(qrtend+prf)*arcf[k]);
            nr[k-1] = 1./mu[k-1]*(mu[k]*nr[k]+dz[k]*(nrtend+pnrf)*arcf[k]);
            nr[k-1] = Kokkos::max(nr[k-1],0.);
          } else {
            qr[k-1] = 0;
            nr[k-1] = 0;
          }
          if (qr[k-1] <= 0) { qr[k-1] = 0; nr[k-1] = 0; }

          // freeze rain homogeneously at -40 C
          Real fhmrm_km1 = 0;  // fhmrm(i,k-1)
          if (t[k-1] < 233.15 && qr[k-1] > 0) {
            dum = xlf/cp*qr[k-1];
            if (t[k-1]+dum > 233.15) {
              dum = -(t[k-1]-233.15)*cp/xlf;
              dum = dum/qr[k-1];
              dum = Kokkos::max(0.,dum);
              dum = Kokkos::min(1.,dum);
            } else {
              dum = 1.;
            }
            fhmrm_km1 = -mu[k-1]*dum*qr[k-1]/dz[k];
            if (k-1 == jt+1 && (qrtend*arcf[k]+fhmrm_km1) < 0) {
              fhmrm_km1 = -qrtend*arcf[k];
              dum = -fhmrm_km1*dz[k]/mu[k-1]/qr[k-1];
            }
            qg[k-1] = qg[k-1]+dum*qr[k-1];
            ng[k-1] = ng[k-1]+dum*nr[k-1];
            ng[k-1] = Kokkos::max(ng[k-1],0.);
            qr[k-1] = (1.-dum)*qr[k-1];
            nr[k-1] = (1.-dum)*nr[k-1];
            nr[k-1] = Kokkos::max(nr[k-1],0.);
          }

          // snow detrainment adjustment
          dum = Kokkos::min((qnitend+qrtend+qgtend)*arcf[k],(qnitend+qgtend)*arcf[k]-fhmrm_km1);
          if (dum+dsfm_km1 < 0) {
            if (dsfm_km1 != 0) {
              dsfn_km1 = dsfn_km1*(-dum*omsm)/dsfm_km1;
              dsfm_km1 = -dum*omsm;
              qnide[k] = -dsfm_km1/du[k-1];
              nsde[k]  = -dsfn_km1/du[k-1];
              qni[k-1] = qni[k-1] + dz[k]*du[k-1]*(qni[k-1]-qnide[k])/mu[k-1];
              ns[k-1]  = ns[k-1]  + dz[k]*du[k-1]*(ns[k-1]-nsde[k])/mu[k-1];
              ns[k-1]  = Kokkos::max(ns[k-1],0.);
            }
          }

          rprd[k-1] = (qnitend+qrtend+qgtend)*arcf[k] + dsfm_km1;
          sprd[k-1] = (qnitend+qgtend)*arcf[k] - fhmrm_km1 + dsfm_km1;

          // cloud water
          if (k <= kqc) {
            qc[k-1] = (mu[k]*qc[k]-fholm+dz[k]*qctend*arcf[k]+dz[k]*cmel[k-1])/(mu[k-1]+dz[k]*du[k-1]);
            qcde[k] = qc[k-1];
            nc[k-1] = (mu[k]*nc[k]-fholn+dz[k]*nctend*arcf[k])/(mu[k-1]+dz[k]*du[k-1]);
            nc[k-1] = Kokkos::max(nc[k-1],0.);
            ncde[k] = nc[k-1];
          } else {
            qc[k-1] = 0;
            nc[k-1] = 0;
          }
          if (qc[k-1] <= 0) { qc[k-1] = 0; nc[k-1] = 0; }

          // cloud ice
          if (k <= kqi) {
            qi[k-1] = (mu[k]*qi[k]+fholm+dz[k]*qitend*arcf[k]+dz[k]*cmei[k-1])/(mu[k-1]+dz[k]*du[k-1]);
            qide[k] = qi[k-1];
            ni[k-1] = (mu[k]*ni[k]+fholn+dz[k]*nitend*arcf[k])/(mu[k-1]+dz[k]*du[k-1]);
            ni[k-1] = Kokkos::max(ni[k-1],0.);
            nide[k] = ni[k-1];
          } else {
            qi[k-1] = 0;
            ni[k-1] = 0;
          }
          if (qi[k-1] <= 0) { qi[k-1] = 0; ni[k-1] = 0; }

          frz[k-1] = cmei[k-1] + arcf[k]*(prb+mnuccc+mnucct+msacwi+
                     pracs+mnuccr+psacws+pracg+psacwg+pgsacw+pgracs+
                     piacr+piacrs+qmultg+qmultrg+psacwi) - fhmlm_km1 - fhmrm_km1;

          //------------------------------------------------------------------------------------
          // size distribution parameters based on in-cloud cloud water/ice at k-1
          // cloud ice
          if (qi[k-1] >= qsmall) {
            ni[k-1] = Kokkos::min(ni[k-1],qi[k-1]*1.e20);
            lami[k-1] = Kokkos::pow(gam_1pdi*ci*ni[k-1]/qi[k-1],1./di);
            n0i[k-1]  = ni[k-1]*lami[k-1];
            const Real lammax = 1./10.e-6;
            const Real lammin = 1./(2.*dcs);
            if (lami[k-1] < lammin) {
              lami[k-1] = lammin;
              n0i[k-1]  = Kokkos::pow(lami[k-1],di+1.)*qi[k-1]/(ci*gam_1pdi);
              ni[k-1]   = n0i[k-1]/lami[k-1];
            } else if (lami[k-1] > lammax) {
              lami[k-1] = lammax;
              n0i[k-1]  = Kokkos::pow(lami[k-1],di+1.)*qi[k-1]/(ci*gam_1pdi);
              ni[k-1]   = n0i[k-1]/lami[k-1];
            }
          } else {
            lami[k-1] = 0;
            n0i[k-1]  = 0;
          }
          nide[k] = ni[k-1];

          // cloud water
          if (qc[k-1] >= qsmall) {
            nc[k-1] = Kokkos::min(nc[k-1],qc[k-1]*1.e20);
            pgam[k-1] = 0.0005714*(nc[k-1]/1.e6/rho[k-1])+0.2714;
            pgam[k-1] = 1./Kokkos::pow(pgam[k-1],2.)-1.;
            pgam[k-1] = Kokkos::max(pgam[k-1],2.);
            pgam[k-1] = Kokkos::min(pgam[k-1],15.);
            lamc[k-1] = Kokkos::pow(pi/6.*rhow*nc[k-1]*Kokkos::tgamma(pgam[k-1]+4.)/
                                    (qc[k-1]*Kokkos::tgamma(pgam[k-1]+1.)),1./3.);
            const Real lammin = (pgam[k-1]+1.)/40.e-6;
            const Real lammax = (pgam[k-1]+1.)/1.e-6;
            if (lamc[k-1] < lammin) {
              lamc[k-1] = lammin;
              nc[k-1] = 6.*Kokkos::pow(lamc[k-1],3.)*qc[k-1]*Kokkos::tgamma(pgam[k-1]+1.)/
                        (pi*rhow*Kokkos::tgamma(pgam[k-1]+4.));
            } else if (lamc[k-1] > lammax) {
              lamc[k-1] = lammax;
              nc[k-1] = 6.*Kokkos::pow(lamc[k-1],3.)*qc[k-1]*Kokkos::tgamma(pgam[k-1]+1.)/
                        (pi*rhow*Kokkos::tgamma(pgam[k-1]+4.));
            }
            cdist1[k-1] = nc[k-1]/Kokkos::tgamma(pgam[k-1]+1.);
          } else {
            lamc[k-1]   = 0;
            cdist1[k-1] = 0;
          }
          ncde[k] = nc[k-1];

          if (k-1 == jt+1) {
            qcde[k-1] = qc[k-1];
            ncde[k-1] = nc[k-1];
            qide[k-1] = qi[k-1];
            nide[k-1] = ni[k-1];
          }

          // size distribution parameters for precip at k-1
          // rain
          if (qr[k-1] >= qsmall) {
            lamr[k-1] = Kokkos::pow(pi*rhow*nr[k-1]/qr[k-1],1./3.);
            n0r[k-1]  = nr[k-1]*lamr[k-1];
            const Real lammax = 1./150.e-6;
            const Real lammin = 1./3000.e-6;
            if (lamr[k-1] < lammin) {
              lamr[k-1] = lammin;
              n0r[k-1]  = Kokkos::pow(lamr[k-1],4.)*qr[k-1]/(pi*rhow);
              nr[k-1]   = n0r[k-1]/lamr[k-1];
            } else if (lamr[k-1] > lammax) {
              lamr[k-1] = lammax;
              n0r[k-1]  = Kokkos::pow(lamr[k-1],4.)*qr[k-1]/(pi*rhow);
              nr[k-1]   = n0r[k-1]/lamr[k-1];
            }
            unr[k-1] = Kokkos::min(arn[k-1]*gam_1pbr/Kokkos::pow(lamr[k-1],br),10.);
            umr[k-1] = Kokkos::min(arn[k-1]*gam_4pbr/(6.*Kokkos::pow(lamr[k-1],br)),10.);
          } else {
            lamr[k-1] = 0; n0r[k-1] = 0; umr[k-1] = 0; unr[k-1] = 0;
          }
          // snow
          if (qni[k-1] >= qsmall) {
            lams[k-1] = Kokkos::pow(gam_1pds*cs*ns[k-1]/qni[k-1],1./ds);
            n0s[k-1]  = ns[k-1]*lams[k-1];
            const Real lammax = 1./dcs;
            const Real lammin = 1./5000.e-6;
            if (lams[k-1] < lammin) {
              lams[k-1] = lammin;
              n0s[k-1]  = Kokkos::pow(lams[k-1],ds+1.)*qni[k-1]/(cs*gam_1pds);
              ns[k-1]   = n0s[k-1]/lams[k-1];
            } else if (lams[k-1] > lammax) {
              lams[k-1] = lammax;
              n0s[k-1]  = Kokkos::pow(lams[k-1],ds+1.)*qni[k-1]/(cs*gam_1pds);
              ns[k-1]   = n0s[k-1]/lams[k-1];
            }
            const Real dumr = Kokkos::pow(rhosu/rho[k],0.54);
            ums[k-1] = Kokkos::min(asn[k-1]*gam_4pbs/(6.*Kokkos::pow(lams[k-1],bs)),1.2*dumr);
            uns[k-1] = Kokkos::min(asn[k-1]*gam_1pbs/Kokkos::pow(lams[k-1],bs),1.2*dumr);
          } else {
            lams[k-1] = 0; n0s[k-1] = 0; ums[k-1] = 0; uns[k-1] = 0;
          }
          nsde[k] = ns[k-1];
          if (k-1 == jt+1) {
            // no snow detrainment between jt and jt+1
            qnide[k-1] = 0;
            nsde[k-1]  = 0;
          }
          // graupel
          if (qg[k-1] >= qsmall) {
            lamg[k-1] = Kokkos::pow(gam_1pdg*cg*ng[k-1]/qg[k-1],1./dg);
            n0g[k-1]  = ng[k-1]*lamg[k-1];
            const Real lammax = 1./20.e-6;
            const Real lammin = 1./5000.e-6;
            if (lamg[k-1] < lammin) {
              lamg[k-1] = lammin;
              n0g[k-1]  = Kokkos::pow(lamg[k-1],4.)*qg[k-1]/(gam_1pdg*cg);
              ng[k-1]   = n0g[k-1]/lamg[k-1];
            } else if (lamg[k-1] > lammax) {
              lamg[k-1] = lammax;
              n0g[k-1]  = Kokkos::pow(lamg[k-1],4.)*qg[k-1]/(gam_1pdg*cg);
              ng[k-1]   = n0g[k-1]/lamg[k-1];
            }
            const Real dumr = Kokkos::pow(rhosu/rho[k],0.54);
            umg[k-1] = Kokkos::min(agn[k-1]*gam_4pbg/(6.*Kokkos::pow(lamg[k-1],bg)),20.*dumr);
            ung[k-1] = Kokkos::min(agn[k-1]*gam_1pbg/Kokkos::pow(lamg[k-1],bg),20.*dumr);
          } else {
            lamg[k-1] = 0; n0g[k-1] = 0; umg[k-1] = 0; ung[k-1] = 0;
          }

        } // k > jt .and. k <= jb ...

        // if rain/snow mix ratio is zero so should number concentration
        if (qni[k-1] < qsmall) { qni[k-1] = 0; ns[k-1] = 0; }
        if (qr[k-1]  < qsmall) { qr[k-1]  = 0; nr[k-1] = 0; }
        if (qg[k-1]  < qsmall) { qg[k-1]  = 0; ng[k-1] = 0; }
        if (qi[k-1]  < qsmall) { qi[k-1]  = 0; ni[k-1] = 0; }
        if (qc[k-1]  < qsmall) { qc[k-1]  = 0; nc[k-1] = 0; }
        nr[k-1] = Kokkos::max(nr[k-1],0.);
        ns[k-1] = Kokkos::max(ns[k-1],0.);
        ng[k-1] = Kokkos::max(ng[k-1],0.);
        ni[k-1] = Kokkos::max(ni[k-1],0.);
        nc[k-1] = Kokkos::max(nc[k-1],0.);

      } // k loop
    } // it loop
  } // ltrue

  //------------------------------------------------------------------------------------------------
  // copy outputs back to 0-based views
  for (Int k = 1; k <= pver; ++k) {
    qc_o(k-1)    = qc[k];
    qi_o(k-1)    = qi[k];
    qcde_o(k-1)  = qcde[k];
    qide_o(k-1)  = qide[k];
    qnide_o(k-1) = qnide[k];
    ncde_o(k-1)  = ncde[k];
    nide_o(k-1)  = nide[k];
    nsde_o(k-1)  = nsde[k];
    rprd_o(k-1)  = rprd[k];
    sprd_o(k-1)  = sprd[k];
    frz_o(k-1)   = frz[k];
  }
}

#endif // ZM_MICROPHYSICS_INLINE_HPP
