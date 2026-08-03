/* 3D elastic/viscoelastic time-domain FD modeling, vacuum topography */
/* PATCH (Stage 3) over the paper's 3D-chain Mewefd3d_vac.c
 * (which in turn derives from Mewefd3d_omp.c, CSM 2008):
 *
 *   1. SLS L=1 (Zener) with two relaxation channels (P in the trace, S
 *      in the deviatoric, a la Robertsson 1994) — SAME patch validated
 *      in 2D (Mewefd2d_visco_vac.c, gates V2/V3 of Stage 2):
 *      sigma = C_R:eps + r;  r^{n+1} = cnA*( cnB*r^n + w*(eps^{n+1}-eps^n) )
 *      [Crank-Nicolson]. In 3D: 6 memories (rxx,ryy,rzz,rxy,ryz,rzx) +
 *      6 previous-step strains.
 *      Optional inputs: taup= (tau_eps^P), taus= (tau_eps^S),
 *      tauo= (tau_sigma), grids (z,x,y) like ccc. RELAXED INPUT
 *      CONVENTION: ccc holds the RELAXED moduli (low-freq vp/vs);
 *      M(w) = M_R*(1+iw*taueps)/(1+iw*tausig). taup=taus=tauo => memory
 *      inert => identical to the elastic branch (twin in the same
 *      binary). Without taup= the binary is pure ELASTIC (original
 *      branch byte-identical).
 *
 *   2. vacmode= (int, default 0) in the buoyancy pre-computation:
 *      0: frozen air (u=0 above the topography) — IDENTICAL to the
 *         paper's sfewefd3d_vac;
 *      1: air with free traction — vacuum cells receive the buoyancy
 *         from the FIRST rock below in the column (moduli already
 *         null): the displacement field continues across the surface,
 *         reproducing the stock free=y along the topography (validated
 *         in 2D: V1 corr 1.0000/ppv 1.000 on a flat surface).
 *
 *   Inherited from Mewefd3d_vac.c: rhomin= (default 0.01 g/cm3) — cells
 *   with den < rhomin are vacuum (null coefficients, free surface
 *   emerges at the rock-vacuum interface).
 *
 * Original: Colorado School of Mines, 2008 (Jeff Shragge)
 * Vacuum: 2026; SLS+vacmode: Stage 3, 2026
 */
/*
  Copyright (C) 2008 Colorado School of Mines

  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2 of the License, or
  (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program; if not, write to the Free Software
  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
*/
#include <rsf.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "fdutil.h"

#define NOP 4 /* derivative operator half-size */

/*------------------------------------------------------------*/
/* CENTERED derivatives */
#define C1 4.0f/5.0f
#define C2 -1.0f/5.0f
#define C3 4.0f/105.0f
#define C4 -1.0f/280.0f
#define Dx(a,ix,iy,iz,s) (C4*(a[iy][ix+4][iz] - a[iy][ix-4][iz]) +	\
			  C3*(a[iy][ix+3][iz] - a[iy][ix-3][iz]) +	\
			  C2*(a[iy][ix+2][iz] - a[iy][ix-2][iz]) +	\
			  C1*(a[iy][ix+1][iz] - a[iy][ix-1][iz])  )*s
#define Dy(a,ix,iy,iz,s) (C4*(a[iy+4][ix][iz] - a[iy-4][ix][iz]) +	\
			  C3*(a[iy+3][ix][iz] - a[iy-3][ix][iz]) +	\
			  C2*(a[iy+2][ix][iz] - a[iy-2][ix][iz]) +	\
			  C1*(a[iy+1][ix][iz] - a[iy-1][ix][iz])  )*s
#define Dz(a,ix,iy,iz,s) (C4*(a[iy][ix][iz+4] - a[iy][ix][iz-4]) +	\
			  C3*(a[iy][ix][iz+3] - a[iy][ix][iz-3]) +	\
			  C2*(a[iy][ix][iz+2] - a[iy][ix][iz-2]) +	\
			  C1*(a[iy][ix][iz+1] - a[iy][ix][iz-1])  )*s


int main(int argc, char* argv[])
{
    bool verb,fsrf,snap,ssou,dabc,opot;
    bool visco;                /* patch: SLS enabled if taup= given */
    int  jsnap,ntsnap,jdata;
    float rhomin; /* vacuum density threshold */
    int  vacmode; /* patch: 0=frozen air (paper's 3D chain);
                            1=air with free traction (free=y on the
                            topography) */

    /* I/O files */
    sf_file Fwav=NULL; /* wavelet   */
    sf_file Fsou=NULL; /* sources   */
    sf_file Frec=NULL; /* receivers */
    sf_file Fccc=NULL; /* velocity  */
    sf_file Fden=NULL; /* density   */
    sf_file Fdat=NULL; /* data      */
    sf_file Fwfl=NULL; /* wavefield */
    sf_file Ftep=NULL; /* patch: tau_eps^P */
    sf_file Ftes=NULL; /* patch: tau_eps^S */
    sf_file Ftso=NULL; /* patch: tau_sigma */

    /* cube axes */
    sf_axis at,ax,ay,az;
    sf_axis as,ar,ac;

    int     nt,nz,nx,ny,ns,nr,nc,nb;
    int     it,iz,ix,iy;
    float   dt,dz,dx,dy,idz,idx,idy;

    /* FDM structure */
    fdm3d    fdm=NULL;
    abcone3d /* abcp=NULL, */ abcs=NULL;
    sponge   spo=NULL;

    /* I/O arrays */
    float***ww=NULL;           /* wavelet   */
    pt3d   *ss=NULL;           /* sources   */
    pt3d   *rr=NULL;           /* receivers */
    float **dd=NULL;           /* data      */

    /*------------------------------------------------------------*/
    float ***tt=NULL;
    float ***ro=NULL;           /* density */

    /* orthorombic footprint - 9 coefficients */
    /* c11 c12 c13
       .   c22 c23
       .   .   c33
                  c44
                     c55
                        c66 */
    float ***c11=NULL;
    float ***c22=NULL;
    float ***c33=NULL;
    float ***c44=NULL;
    float ***c55=NULL;
    float ***c66=NULL;
    float ***c12=NULL;
    float ***c13=NULL;
    float ***c23=NULL;
    float ***vp,***vs;
    float ***qp=NULL,***qsx=NULL,***qsy=NULL,***qsz=NULL;

    /*------------------------------------------------------------*/
    /* displacement: um = U @ t-1; uo = U @ t; up = U @ t+1 */
    float ***umz,***uoz,***upz,***uaz,***utz;
    float ***umx,***uox,***upx,***uax,***utx;
    float ***umy,***uoy,***upy,***uay,***uty;

    /* stress/strain tensor */
    float ***tzz,***txx,***tyy,***txy,***tyz,***tzx;
    float    szz,   sxx,   syy,   sxy,   syz,   szx;

    /* patch SLS: state (memory + previous strain) and coefficients */
    float ***rxx=NULL,***ryy=NULL,***rzz=NULL;
    float ***rxy=NULL,***ryz=NULL,***rzx=NULL;   /* memory */
    float ***pxx=NULL,***pyy=NULL,***pzz=NULL;
    float ***pxy=NULL,***pyz=NULL,***pzx=NULL;   /* previous-step eps */
    float ***wPP=NULL,***wSS=NULL;               /* C_R*(taueps/tausig-1) */
    float ***cnA=NULL,***cnB=NULL;               /* Crank-Nicolson A, B */
    float exx,eyy,ezz,exy,eyz,ezx;
    float dexx,deyy,dezz,dexy,deyz,dezx,dth;

    /*------------------------------------------------------------*/
    /* linear interpolation weights/indices */
    lint3d cs,cr;

    /* Gaussian bell */
    int nbell;

    /* wavefield cut params */
    sf_axis   acz=NULL,acx=NULL,acy=NULL;
    int       nqz,nqx,nqy;
    float     oqz,oqx,oqy;
    float     dqz,dqx,dqy;
    float     ***uc=NULL;

    /*------------------------------------------------------------*/
    /* init RSF */
    sf_init(argc,argv);

    /*------------------------------------------------------------*/
    /* OMP parameters */
#ifdef _OPENMP
    omp_init();
#endif
    /*------------------------------------------------------------*/

    /*------------------------------------------------------------*/
    /* execution flags */
    if(! sf_getbool("verb",&verb)) verb=false; /* verbosity flag */
    if(! sf_getbool("snap",&snap)) snap=false; /* wavefield snapshots flag */
    if(! sf_getbool("free",&fsrf)) fsrf=false; /* free surface flag */
    if(! sf_getbool("ssou",&ssou)) ssou=false; /* stress source */
    if(! sf_getbool("dabc",&dabc)) dabc=false; /* absorbing BC */
    if(! sf_getbool("opot",&opot)) opot=false; /* output potentials */
    if(! sf_getfloat("rhomin",&rhomin)) rhomin=0.01f; /* vacuum density threshold (g/cm3) */
    if(! sf_getint("vacmode",&vacmode)) vacmode=0;
    /* 0: frozen air (3D chain); 1: air with free traction */
    if(verb) sf_warning("rhomin=%g vacmode=%d",rhomin,vacmode);

    /* patch: SLS enabled if taup= is given (requires taus= and tauo=) */
    visco = (NULL != sf_getstring("taup"));
    if(verb) sf_warning("visco=%d",visco);
    /*------------------------------------------------------------*/

    /*------------------------------------------------------------*/
    /* I/O files */
    Fwav = sf_input ("in" ); /* wavelet   */
    Fccc = sf_input ("ccc"); /* stiffness */
    Fden = sf_input ("den"); /* density   */
    Fsou = sf_input ("sou"); /* sources   */
    Frec = sf_input ("rec"); /* receivers */
    Fwfl = sf_output("wfl"); /* wavefield */
    Fdat = sf_output("out"); /* data      */
    if(visco) {
	Ftep = sf_input("taup"); /* patch: tau_eps^P (grid nz x nx x ny) */
	Ftes = sf_input("taus"); /* patch: tau_eps^S (grid nz x nx x ny) */
	Ftso = sf_input("tauo"); /* patch: tau_sigma (grid nz x nx x ny) */
    }
    /*------------------------------------------------------------*/

    /*------------------------------------------------------------*/
    /* axes */
    at = sf_iaxa(Fwav,3); sf_setlabel(at,"t"); if(verb) sf_raxa(at); /* time */
    az = sf_iaxa(Fccc,1); sf_setlabel(az,"z"); if(verb) sf_raxa(az); /* depth */
    ax = sf_iaxa(Fccc,2); sf_setlabel(ax,"x"); if(verb) sf_raxa(ax); /* space x */
    ay = sf_iaxa(Fccc,3); sf_setlabel(ay,"y"); if(verb) sf_raxa(ay); /* space y */

    as = sf_iaxa(Fsou,2); sf_setlabel(as,"s"); if(verb) sf_raxa(as); /* sources */
    ar = sf_iaxa(Frec,2); sf_setlabel(ar,"r"); if(verb) sf_raxa(ar); /* receivers */

    nt = sf_n(at); dt = sf_d(at);
    nz = sf_n(az); dz = sf_d(az);
    nx = sf_n(ax); dx = sf_d(ax);
    ny = sf_n(ay); dy = sf_d(ay);

    ns = sf_n(as);
    nr = sf_n(ar);
    /*------------------------------------------------------------*/

    /*------------------------------------------------------------*/
    /* other execution parameters */
    if(! sf_getint("nbell",&nbell)) nbell=5;  /* bell size */
    if(verb) sf_warning("nbell=%d",nbell);
    if(! sf_getint("jdata",&jdata)) jdata=1;
    if(snap) {  /* save wavefield every *jsnap* time steps */
	if(! sf_getint("jsnap",&jsnap)) jsnap=nt;
    }
    /*------------------------------------------------------------*/

    /*------------------------------------------------------------*/
    /* expand domain for FD operators and ABC */
    if( !sf_getint("nb",&nb) || nb<NOP) nb=NOP;

    fdm=fdutil3d_init(verb,fsrf,az,ax,ay,nb,1);
    fdbell3d_init(nbell);

    sf_setn(az,fdm->nzpad); sf_seto(az,fdm->ozpad); if(verb) sf_raxa(az);
    sf_setn(ax,fdm->nxpad); sf_seto(ax,fdm->oxpad); if(verb) sf_raxa(ax);
    sf_setn(ay,fdm->nypad); sf_seto(ay,fdm->oypad); if(verb) sf_raxa(ay);
    /*------------------------------------------------------------*/

    /* 3D vector components */
    nc=3;
    if(opot) {
	ac=sf_maxa(nc+1,0,1);
    } else {
	ac=sf_maxa(nc  ,0,1);
    }

    /*------------------------------------------------------------*/
    /* setup output data header */
    sf_oaxa(Fdat,ar,1);
    sf_oaxa(Fdat,ac,2);

    sf_setn(at,nt/jdata);
    sf_setd(at,dt*jdata);
    sf_oaxa(Fdat,at,3);

    /* setup output wavefield header */
    if(snap) {
	if(!sf_getint  ("nqz",&nqz)) nqz=sf_n(az);
	if(!sf_getint  ("nqx",&nqx)) nqx=sf_n(ax);
	if(!sf_getint  ("nqy",&nqy)) nqy=sf_n(ay);

	if(!sf_getfloat("oqz",&oqz)) oqz=sf_o(az);
	if(!sf_getfloat("oqx",&oqx)) oqx=sf_o(ax);
	if(!sf_getfloat("oqy",&oqy)) oqy=sf_o(ay);

	dqz=sf_d(az);
	dqx=sf_d(ax);
	dqy=sf_d(ay);

	acz = sf_maxa(nqz,oqz,dqz); sf_raxa(acz);
	acx = sf_maxa(nqx,oqx,dqx); sf_raxa(acx);
	acy = sf_maxa(nqy,oqy,dqy); sf_raxa(acy);
	/* TODO: check if the imaging window fits in the wavefield domain */

	uc=sf_floatalloc3(sf_n(acz),sf_n(acx),sf_n(acy));

	ntsnap=0;
	for(it=0; it<nt; it++) {
	    if(it%jsnap==0) ntsnap++;
	}
	sf_setn(at,  ntsnap);
	sf_setd(at,dt*jsnap);
	if(verb) sf_raxa(at);

	sf_oaxa(Fwfl,acz,1);
	sf_oaxa(Fwfl,acx,2);
	sf_oaxa(Fwfl,acy,3);
	sf_oaxa(Fwfl,ac, 4);
	sf_oaxa(Fwfl,at, 5);
    }

    /*------------------------------------------------------------*/
    /* source array */
    ww=sf_floatalloc3(ns,nc,nt);
    sf_floatread(ww[0][0],nt*nc*ns,Fwav);

    /* data array */
    if(opot) {
	dd=sf_floatalloc2(nr,nc+1);
    } else {
	dd=sf_floatalloc2(nr,nc  );
    }

    /*------------------------------------------------------------*/
    /* setup source/receiver coordinates */
    ss = (pt3d*) sf_alloc(ns,sizeof(*ss));
    rr = (pt3d*) sf_alloc(nr,sizeof(*rr));

    pt3dread1(Fsou,ss,ns,3); /* read (x,y,z) coordinates */
    pt3dread1(Frec,rr,nr,3); /* read (x,y,z) coordinates */

    cs = lint3d_make(ns,ss,fdm);
    cr = lint3d_make(nr,rr,fdm);

    /*------------------------------------------------------------*/
    /* setup FD coefficients */
    idz = 1/dz;
    idx = 1/dx;
    idy = 1/dy;

    /*------------------------------------------------------------*/
    tt = sf_floatalloc3(nz,nx,ny);

    ro =sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c11=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c22=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c33=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c44=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c55=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c66=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c12=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c13=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    c23=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);

    /* input density */
    sf_floatread(tt[0][0],nz*nx*ny,Fden);     expand3d(tt,ro ,fdm);

    /* input stiffness */
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c11,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c22,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c33,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c44,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c55,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c66,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c12,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c13,fdm);
    sf_floatread(tt[0][0],nz*nx*ny,Fccc );    expand3d(tt,c23,fdm);

    /* patch SLS: tau grids -> per-cell coefficients.
       wPP = c11_R*(tauepsP/tausig - 1)   (P channel, relaxed pi modulus)
       wSS = c55_R*(tauepsS/tausig - 1)   (S channel, relaxed mu)
       cnA = 1/(1 + dt/(2 tausig)),  cnB = 1 - dt/(2 tausig)
       r^{n+1} = cnA*( cnB*r^n + w*(eps^{n+1}-eps^n) )  [Crank-Nicolson,
       same discretization validated in 2D]. Isotropy assumed
       (c22=c33=c11, c44=c55=c66=mu, cij=c11-2mu — guaranteed by the
       paper's SConstruct and by the tau extractor). */
    if(visco) {
	wPP=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	wSS=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	cnA=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	cnB=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);

	sf_floatread(tt[0][0],nz*nx*ny,Ftep); expand3d(tt,wPP,fdm); /* temporary tep */
	sf_floatread(tt[0][0],nz*nx*ny,Ftes); expand3d(tt,wSS,fdm); /* temporary tes */
	sf_floatread(tt[0][0],nz*nx*ny,Ftso); expand3d(tt,cnB,fdm); /* temporary tso */

	for        (iy=0; iy<fdm->nypad; iy++) {
	    for    (ix=0; ix<fdm->nxpad; ix++) {
		for(iz=0; iz<fdm->nzpad; iz++) {
		    float tso = cnB[iy][ix][iz];
		    if(tso<=0.0f) sf_error("tauo must be > 0");
		    wPP[iy][ix][iz] = c11[iy][ix][iz]*(wPP[iy][ix][iz]/tso - 1.0f);
		    wSS[iy][ix][iz] = c55[iy][ix][iz]*(wSS[iy][ix][iz]/tso - 1.0f);
		    cnA[iy][ix][iz] = 1.0f/(1.0f + dt/(2.0f*tso));
		    cnB[iy][ix][iz] = 1.0f - dt/(2.0f*tso);
		}
	    }
	}

	rxx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	ryy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	rzz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	rxy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	ryz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	rzx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	pxx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	pyy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	pzz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	pxy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	pyz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	pzx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	for        (iy=0; iy<fdm->nypad; iy++) {
	    for    (ix=0; ix<fdm->nxpad; ix++) {
		for(iz=0; iz<fdm->nzpad; iz++) {
		    rxx[iy][ix][iz]=0; ryy[iy][ix][iz]=0; rzz[iy][ix][iz]=0;
		    rxy[iy][ix][iz]=0; ryz[iy][ix][iz]=0; rzx[iy][ix][iz]=0;
		    pxx[iy][ix][iz]=0; pyy[iy][ix][iz]=0; pzz[iy][ix][iz]=0;
		    pxy[iy][ix][iz]=0; pyz[iy][ix][iz]=0; pzx[iy][ix][iz]=0;
		}
	    }
	}
    }

    free(**tt); free(*tt); free(tt);

    /*------------------------------------------------------------*/
    if(dabc) {
	/* one-way abc setup   */
	vp = sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	vs = sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	for        (iy=0; iy<fdm->nypad; iy++) {
	    for    (ix=0; ix<fdm->nxpad; ix++) {
		for(iz=0; iz<fdm->nzpad; iz++) {
		    if(ro[iy][ix][iz] > rhomin) {
			vp[iy][ix][iz] = sqrt( c11[iy][ix][iz]/ro[iy][ix][iz] );
			vs[iy][ix][iz] = sqrt( c55[iy][ix][iz]/ro[iy][ix][iz] );
		    } else {
			vp[iy][ix][iz] = 0.0f; /* vacuum */
			vs[iy][ix][iz] = 0.0f;
		    }
		}
	    }
	}
/*	abcp = abcone3d_make(NOP,dt,vp,fsrf,fdm); */
	abcs = abcone3d_make(NOP,dt,vs,fsrf,fdm);
	free(**vp); free(*vp); free(vp);
	free(**vs); free(*vs); free(vs);

	/* sponge abc setup */
	spo = sponge_make(fdm->nb);
    }

    /*------------------------------------------------------------*/
    /* precompute 1/ro * dt^2  (buoyancy)                         */
    /* patch vacuum: den < rhomin =>
       vacmode=0: factor 0 — displacement never updated in the air
         (u=0 above the topography; identical to the paper's
         sfewefd3d_vac, which under-represents the vertical Rayleigh
         because the surface-rock strain stencils read zeros);
       vacmode=1: buoyancy from the FIRST rock below in the column —
         the air (moduli already null) accelerates from the stress
         gradients of the neighboring rock and the displacement field
         continues across the surface, reproducing the stock free=y
         along the topography. */
    for        (iy=0; iy<fdm->nypad; iy++) {
	for    (ix=0; ix<fdm->nxpad; ix++) {
	    float rref = 0.0f;
	    if(vacmode==1) {
		for(iz=0; iz<fdm->nzpad; iz++) {
		    if(ro[iy][ix][iz] > rhomin) { rref = ro[iy][ix][iz]; break; }
		}
	    }
	    for(iz=0; iz<fdm->nzpad; iz++) {
		if(ro[iy][ix][iz] > rhomin)
		    ro[iy][ix][iz] = dt*dt/ro[iy][ix][iz];
		else
		    ro[iy][ix][iz] = (rref > 0.0f) ? dt*dt/rref : 0.0f;
	    }
	}
     }

    /*------------------------------------------------------------*/
    /* allocate wavefield arrays */
    umz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    uoz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    upz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    uaz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);

    umx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    uox=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    upx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    uax=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);

    umy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    uoy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    upy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    uay=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);

    tzz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    tyy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    txx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    txy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    tyz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    tzx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);

    for        (iy=0; iy<fdm->nypad; iy++) {
	for    (ix=0; ix<fdm->nxpad; ix++) {
	    for(iz=0; iz<fdm->nzpad; iz++) {
		umz[iy][ix][iz]=0; umx[iy][ix][iz]=0; umy[iy][ix][iz]=0;
		uoz[iy][ix][iz]=0; uox[iy][ix][iz]=0; uoy[iy][ix][iz]=0;
		upz[iy][ix][iz]=0; upx[iy][ix][iz]=0; upy[iy][ix][iz]=0;
		uaz[iy][ix][iz]=0; uax[iy][ix][iz]=0; uay[iy][ix][iz]=0;
	    }
	}
    }

    if(opot) {
	qp =sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	qsx=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	qsy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
	qsz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
    }

    /*------------------------------------------------------------*/
    /*
     *  MAIN LOOP
     */
    /*------------------------------------------------------------*/
    if(verb) fprintf(stderr,"\n");
    for (it=0; it<nt; it++) {
	if(verb) fprintf(stderr,"\b\b\b\b\b%d",it);

	/*------------------------------------------------------------*/
	/* from displacement to strain                                */
	/*------------------------------------------------------------*/
	/*
	 * exx = Fx(ux)
	 * eyy = Fy(uy)
	 * ezz = Fz(uz)
	 * exy = By(ux) + Bx(uy)
	 * eyz = Bz(uy) + By(uz)
	 * ezx = Bx(uz) + Bz(ux)
	 */
#ifdef _OPENMP
#pragma omp parallel for					\
    schedule(dynamic,fdm->ompchunk)				\
    private(ix,iy,iz)						\
    shared(fdm,txx,tyy,tzz,txy,tyz,tzx,uox,uoy,uoz,idx,idy,idz)
#endif
	for        (iy=NOP; iy<fdm->nypad-NOP; iy++) {
	    for    (ix=NOP; ix<fdm->nxpad-NOP; ix++) {
		for(iz=NOP; iz<fdm->nzpad-NOP; iz++) {

		    txx[iy][ix][iz] = Dx(uox,ix,iy,iz,idx);
		    tyy[iy][ix][iz] = Dy(uoy,ix,iy,iz,idy);
		    tzz[iy][ix][iz] = Dz(uoz,ix,iy,iz,idz);

		    txy[iy][ix][iz] = Dy(uox,ix,iy,iz,idy) + Dx(uoy,ix,iy,iz,idx);
		    tyz[iy][ix][iz] = Dz(uoy,ix,iy,iz,idz) + Dy(uoz,ix,iy,iz,idy);
		    tzx[iy][ix][iz] = Dx(uoz,ix,iy,iz,idx) + Dz(uox,ix,iy,iz,idz);
		}
	    }
	}

	/*------------------------------------------------------------*/
	/* from strain to stress                                      */
	/*------------------------------------------------------------*/
	if(visco) {
	    /* patch SLS: sigma = C_R:eps + r, memory Crank-Nicolson
	       driven by (eps - eps_prev):
	       r_ii^{n+1} = A[ B r_ii + wPP*dth - 2 wSS*(dth - de_ii) ]
	       r_ij^{n+1} = A[ B r_ij + wSS*de_ij ]        (i != j)
	       with dth = dexx+deyy+dezz (P channel in the trace, S
	       in the complement — exact mirror of the isotropic
	       sigma: sigma_ii = pi*th - 2 mu*(th - e_ii) + r_ii).
	       In vacuum w=0 => r=0. taup=taus=tauo => w=0 => identical
	       to the elastic branch. */
#ifdef _OPENMP
#pragma omp parallel for						\
    schedule(dynamic,fdm->ompchunk)					\
    private(ix,iy,iz,sxx,syy,szz,sxy,syz,szx,exx,eyy,ezz,exy,eyz,ezx,dexx,deyy,dezz,dexy,deyz,dezx,dth) \
    shared(fdm,txx,tyy,tzz,txy,tyz,tzx,c11,c22,c33,c44,c55,c66,c12,c13,c23,rxx,ryy,rzz,rxy,ryz,rzx,pxx,pyy,pzz,pxy,pyz,pzx,wPP,wSS,cnA,cnB)
#endif
	    for        (iy=0; iy<fdm->nypad; iy++) {
		for    (ix=0; ix<fdm->nxpad; ix++) {
		    for(iz=0; iz<fdm->nzpad; iz++) {

			exx = txx[iy][ix][iz];
			eyy = tyy[iy][ix][iz];
			ezz = tzz[iy][ix][iz];
			exy = txy[iy][ix][iz];
			eyz = tyz[iy][ix][iz];
			ezx = tzx[iy][ix][iz];

			dexx = exx - pxx[iy][ix][iz];
			deyy = eyy - pyy[iy][ix][iz];
			dezz = ezz - pzz[iy][ix][iz];
			dexy = exy - pxy[iy][ix][iz];
			deyz = eyz - pyz[iy][ix][iz];
			dezx = ezx - pzx[iy][ix][iz];
			dth  = dexx + deyy + dezz;

			rxx[iy][ix][iz] = cnA[iy][ix][iz]*( cnB[iy][ix][iz]*rxx[iy][ix][iz]
			    + wPP[iy][ix][iz]*dth - 2.0f*wSS[iy][ix][iz]*(deyy+dezz) );
			ryy[iy][ix][iz] = cnA[iy][ix][iz]*( cnB[iy][ix][iz]*ryy[iy][ix][iz]
			    + wPP[iy][ix][iz]*dth - 2.0f*wSS[iy][ix][iz]*(dexx+dezz) );
			rzz[iy][ix][iz] = cnA[iy][ix][iz]*( cnB[iy][ix][iz]*rzz[iy][ix][iz]
			    + wPP[iy][ix][iz]*dth - 2.0f*wSS[iy][ix][iz]*(dexx+deyy) );
			rxy[iy][ix][iz] = cnA[iy][ix][iz]*( cnB[iy][ix][iz]*rxy[iy][ix][iz]
			    + wSS[iy][ix][iz]*dexy );
			ryz[iy][ix][iz] = cnA[iy][ix][iz]*( cnB[iy][ix][iz]*ryz[iy][ix][iz]
			    + wSS[iy][ix][iz]*deyz );
			rzx[iy][ix][iz] = cnA[iy][ix][iz]*( cnB[iy][ix][iz]*rzx[iy][ix][iz]
			    + wSS[iy][ix][iz]*dezx );

			pxx[iy][ix][iz] = exx;
			pyy[iy][ix][iz] = eyy;
			pzz[iy][ix][iz] = ezz;
			pxy[iy][ix][iz] = exy;
			pyz[iy][ix][iz] = eyz;
			pzx[iy][ix][iz] = ezx;

			sxx = c11[iy][ix][iz]*exx + c12[iy][ix][iz]*eyy
			    + c13[iy][ix][iz]*ezz + rxx[iy][ix][iz];
			syy = c12[iy][ix][iz]*exx + c22[iy][ix][iz]*eyy
			    + c23[iy][ix][iz]*ezz + ryy[iy][ix][iz];
			szz = c13[iy][ix][iz]*exx + c23[iy][ix][iz]*eyy
			    + c33[iy][ix][iz]*ezz + rzz[iy][ix][iz];

			sxy = c66[iy][ix][iz]*exy + rxy[iy][ix][iz];
			syz = c44[iy][ix][iz]*eyz + ryz[iy][ix][iz];
			szx = c55[iy][ix][iz]*ezx + rzx[iy][ix][iz];

			txx[iy][ix][iz] = sxx;
			tyy[iy][ix][iz] = syy;
			tzz[iy][ix][iz] = szz;

			txy[iy][ix][iz] = sxy;
			tyz[iy][ix][iz] = syz;
			tzx[iy][ix][iz] = szx;
		    }
		}
	    }
	} else {
#ifdef _OPENMP
#pragma omp parallel for						\
    schedule(dynamic,fdm->ompchunk)					\
    private(ix,iy,iz,sxx,syy,szz,sxy,syz,szx)				\
    shared(fdm,txx,tyy,tzz,txy,tyz,tzx,c11,c22,c33,c44,c55,c66,c12,c13,c23)
#endif
	for        (iy=0; iy<fdm->nypad; iy++) {
	    for    (ix=0; ix<fdm->nxpad; ix++) {
		for(iz=0; iz<fdm->nzpad; iz++) {

		    sxx = c11[iy][ix][iz] * txx[iy][ix][iz]
			+ c12[iy][ix][iz] * tyy[iy][ix][iz]
			+ c13[iy][ix][iz] * tzz[iy][ix][iz];
		    syy = c12[iy][ix][iz] * txx[iy][ix][iz]
			+ c22[iy][ix][iz] * tyy[iy][ix][iz]
			+ c23[iy][ix][iz] * tzz[iy][ix][iz];
		    szz = c13[iy][ix][iz] * txx[iy][ix][iz]
			+ c23[iy][ix][iz] * tyy[iy][ix][iz]
			+ c33[iy][ix][iz] * tzz[iy][ix][iz];

		    sxy = c66[iy][ix][iz] * txy[iy][ix][iz];
		    syz = c44[iy][ix][iz] * tyz[iy][ix][iz];
		    szx = c55[iy][ix][iz] * tzx[iy][ix][iz];

		    txx[iy][ix][iz] = sxx;
		    tyy[iy][ix][iz] = syy;
		    tzz[iy][ix][iz] = szz;

		    txy[iy][ix][iz] = sxy;
		    tyz[iy][ix][iz] = syz;
		    tzx[iy][ix][iz] = szx;
		}
	    }
	}
	}

	/*------------------------------------------------------------*/
	/* free surface */
	/*------------------------------------------------------------*/
	if(fsrf) {
#ifdef _OPENMP
#pragma omp parallel for						\
    schedule(dynamic,fdm->ompchunk)					\
    private(ix,iy,iz)							\
    shared(fdm,txx,tyy,tzz,txy,tyz,tzx)
#endif
	    for        (iy=0; iy<fdm->nypad; iy++) {
		for    (ix=0; ix<fdm->nxpad; ix++) {
		    for(iz=0; iz<fdm->nb;    iz++) {
			txx[iy][ix][iz]=0;
			tyy[iy][ix][iz]=0;
			tzz[iy][ix][iz]=0;

			txy[iy][ix][iz]=0;
			tyz[iy][ix][iz]=0;
			tzx[iy][ix][iz]=0;
		    }
		}
	    }
	}

	/*------------------------------------------------------------*/
	/* inject stress source                                       */
	/*------------------------------------------------------------*/
	if(ssou) {
	    lint3d_bell(tzz,ww[it][0],cs);
	    lint3d_bell(txx,ww[it][1],cs);
	    lint3d_bell(tyy,ww[it][2],cs);
	}

	/*------------------------------------------------------------*/
	/* from stress to acceleration                                */
	/*------------------------------------------------------------*/
	/*
	 * ax = Bx(txx) + Fy(txy) + Fz(txz)
	 * ay = Fx(txy) + By(tyy) + Fz(tyz)
	 * az = Fx(txz) + Fy(tyz) + Bz(tzz)
	 */
#ifdef _OPENMP
#pragma omp parallel for					\
    schedule(dynamic,fdm->ompchunk)				\
    private(ix,iy,iz)						\
    shared(fdm,txx,tyy,tzz,txy,tyz,tzx,uax,uay,uaz,idx,idy,idz)
#endif
	for        (iy=NOP; iy<fdm->nypad-NOP; iy++) {
	    for    (ix=NOP; ix<fdm->nxpad-NOP; ix++) {
		for(iz=NOP; iz<fdm->nzpad-NOP; iz++) {
		    uax[iy][ix][iz] = Dx( txx,ix,iy,iz,idx ) + Dy( txy,ix,iy,iz,idy ) + Dz( tzx,ix,iy,iz,idz ) ;
		    uay[iy][ix][iz] = Dx( txy,ix,iy,iz,idx ) + Dy( tyy,ix,iy,iz,idy ) + Dz( tyz,ix,iy,iz,idz ) ;
		    uaz[iy][ix][iz] = Dx( tzx,ix,iy,iz,idx ) + Dy( tyz,ix,iy,iz,idy ) + Dz( tzz,ix,iy,iz,idz ) ;
		}
	    }
	}

	/*------------------------------------------------------------*/
	/* inject acceleration source                                 */
	/*------------------------------------------------------------*/
	if(!ssou) {
	    lint3d_bell(uaz,ww[it][0],cs);
	    lint3d_bell(uax,ww[it][1],cs);
	    lint3d_bell(uay,ww[it][2],cs);
	}

	/*------------------------------------------------------------*/
	/* step forward in time                                       */
	/*------------------------------------------------------------*/
#ifdef _OPENMP
#pragma omp parallel for						\
    schedule(dynamic,fdm->ompchunk)					\
    private(ix,iy,iz)							\
    shared(fdm,uox,uoy,uoz,umx,umy,umz,upx,upy,upz,uax,uay,uaz,ro)
#endif
	for        (iy=0; iy<fdm->nypad; iy++) {
	    for    (ix=0; ix<fdm->nxpad; ix++) {
		for(iz=0; iz<fdm->nzpad; iz++) {
		    upx[iy][ix][iz] = 2*uox[iy][ix][iz]
			-               umx[iy][ix][iz]
			+               uax[iy][ix][iz] * ro[iy][ix][iz];

		    upy[iy][ix][iz] = 2*uoy[iy][ix][iz]
			-               umy[iy][ix][iz]
			+               uay[iy][ix][iz] * ro[iy][ix][iz];

		    upz[iy][ix][iz] = 2*uoz[iy][ix][iz]
			-               umz[iy][ix][iz]
			+               uaz[iy][ix][iz] * ro[iy][ix][iz];

		}
	    }
	}
	/* circulate wavefield arrays */
	utz=umz; uty=umy; utx=umx;
	umz=uoz; umy=uoy; umx=uox;
	uoz=upz; uoy=upy; uox=upx;
	upz=utz; upy=uty; upx=utx;

	if(dabc) {
	    /* one-way ABC */
	    /* abcone3d_apply(uoz,umz,NOP,abcp,fdm); */
	    /* abcone3d_apply(uox,umx,NOP,abcp,fdm); */
	    /* abcone3d_apply(uoy,umy,NOP,abcp,fdm); */

	    abcone3d_apply(uoz,umz,NOP,abcs,fdm);
	    abcone3d_apply(uox,umx,NOP,abcs,fdm);
	    abcone3d_apply(uoy,umy,NOP,abcs,fdm);

	    /* sponge ABC */
	    sponge3d_apply(umz,spo,fdm);
	    sponge3d_apply(uoz,spo,fdm);

	    sponge3d_apply(umx,spo,fdm);
	    sponge3d_apply(uox,spo,fdm);

	    sponge3d_apply(umy,spo,fdm);
	    sponge3d_apply(uoy,spo,fdm);
	}

	/*------------------------------------------------------------*/
	/* cut wavefield and save */
	/*------------------------------------------------------------*/
	if(opot) {

#ifdef _OPENMP
#pragma omp parallel for			\
    schedule(dynamic,fdm->ompchunk)		\
    private(ix,iy,iz)				\
    shared(fdm,uox,uoy,uoz,idx,idy,idz)
#endif
	    for        (iy=NOP; iy<fdm->nypad-NOP; iy++) {
		for    (ix=NOP; ix<fdm->nxpad-NOP; ix++) {
		    for(iz=NOP; iz<fdm->nzpad-NOP; iz++) {

			qp [iy][ix][iz] = Dx( uox,ix,iy,iz,idx )
			    +             Dy( uoy,ix,iy,iz,idy )
			    +             Dz( uoz,ix,iy,iz,idz );

			qsx[iy][ix][iz] = Dy( uoz,ix,iy,iz,idy ) - Dz( uoy,ix,iy,iz,idz );
			qsy[iy][ix][iz] = Dz( uox,ix,iy,iz,idz ) - Dx( uoz,ix,iy,iz,idx );
			qsz[iy][ix][iz] = Dx( uoy,ix,iy,iz,idx ) - Dy( uox,ix,iy,iz,idy );
		    }
		}
	    }

	    if(snap && it%jsnap==0) {
		cut3d(qp ,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

		cut3d(qsz,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

		cut3d(qsx,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

		cut3d(qsy,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);
	    }

	    lint3d_extract(qp , dd[0],cr);
	    lint3d_extract(qsx, dd[1],cr);
	    lint3d_extract(qsy, dd[2],cr);
	    lint3d_extract(qsz, dd[3],cr);
	    if(it%jdata==0) sf_floatwrite(dd[0],nr*(nc+1),Fdat);

	} else {

	    if(snap && it%jsnap==0) {
		cut3d(uoz,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

		cut3d(uox,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

		cut3d(uoy,uc,fdm,acz,acx,acy);
		sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);
	    }

	    lint3d_extract(uoz,dd[0],cr);
	    lint3d_extract(uox,dd[1],cr);
	    lint3d_extract(uoy,dd[2],cr);
	    if(it%jdata==0) sf_floatwrite(dd[0],nr*nc,Fdat);
	}

    }
    if(verb) fprintf(stderr,"\n");

    /*------------------------------------------------------------*/
    /* deallocate arrays */

    free(**ww); free(*ww); free(ww);
    free(ss);
    free(rr);
    free(*dd);  free(dd);

    free(**ro);  free(*ro);  free(ro);
    free(**c11); free(*c11); free(c11);
    free(**c22); free(*c22); free(c22);
    free(**c33); free(*c33); free(c33);
    free(**c44); free(*c44); free(c44);
    free(**c55); free(*c55); free(c55);
    free(**c66); free(*c66); free(c66);
    free(**c12); free(*c12); free(c12);
    free(**c13); free(*c13); free(c13);
    free(**c23); free(*c23); free(c23);

    free(**umz); free(*umz); free(umz);
    free(**uoz); free(*uoz); free(uoz);
    free(**upz); free(*upz); free(upz);
    free(**uaz); free(*uaz); free(uaz);

    free(**umx); free(*umx); free(umx);
    free(**uox); free(*uox); free(uox);
    free(**upx); free(*upx); free(upx);
    free(**uax); free(*uax); free(uax);

    free(**umy); free(*umy); free(umy);
    free(**uoy); free(*uoy); free(uoy);
    free(**upy); free(*upy); free(upy);
    free(**uay); free(*uay); free(uay);

    free(**tzz); free(*tzz); free(tzz);
    free(**txx); free(*txx); free(txx);
    free(**tyy); free(*tyy); free(tyy);
    free(**txy); free(*txy); free(txy);
    free(**tyz); free(*tyz); free(tyz);
    free(**tzx); free(*tzx); free(tzx);

    if(visco) {
	free(**rxx); free(*rxx); free(rxx);
	free(**ryy); free(*ryy); free(ryy);
	free(**rzz); free(*rzz); free(rzz);
	free(**rxy); free(*rxy); free(rxy);
	free(**ryz); free(*ryz); free(ryz);
	free(**rzx); free(*rzx); free(rzx);
	free(**pxx); free(*pxx); free(pxx);
	free(**pyy); free(*pyy); free(pyy);
	free(**pzz); free(*pzz); free(pzz);
	free(**pxy); free(*pxy); free(pxy);
	free(**pyz); free(*pyz); free(pyz);
	free(**pzx); free(*pzx); free(pzx);
	free(**wPP); free(*wPP); free(wPP);
	free(**wSS); free(*wSS); free(wSS);
	free(**cnA); free(*cnA); free(cnA);
	free(**cnB); free(*cnB); free(cnB);
    }

    if (snap) {
       free(**uc);  free(*uc);  free(uc);
    }

    if(opot) {
	free(**qp);  free(*qp);  free(qp);
	free(**qsx); free(*qsx); free(qsx);
	free(**qsy); free(*qsy); free(qsy);
	free(**qsz); free(*qsz); free(qsz);
    }
    /*------------------------------------------------------------*/


    exit (0);
}
