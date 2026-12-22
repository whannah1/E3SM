# Full-model Testing

Full model system testing of EAMxx is done via CIME test cases
(much like the rest of E3SM).

We offer a number of test suites, including:

- `e3sm_eamxx_developer`
      - A handful of quickly-running tests at ultra-low-resolution (`ne4` grid),
        meant to run nightly. Also included in `e3sm_developer`.
- `e3sm_eamxx_integration`
      - Tests meant to run nightly that are more comprehensive than the developer
        suite, mostly at low-resolution (`ne30`). These include coupled cases, the
        doubly-periodic (dp)[^dpxx] configuration, a regionally refined grid, and an aquaplanet.
      - Use `e3sm_eamxx_integration_cpu` on CPU machines to add a threading test.
- `e3sm_eamxx_extra_coverage`
      - Longer tests meant to run weekly, including climate reproducibility and performance.
- `e3sm_eamxx_hires`
      - High-resolution (`ne120` and `ne256`) tests with the v4 tuning, meant to run monthly.
- `e3sm_eamxx_mam4xx_lowres`
      - Tests designed for the MAM4xx aerosol library and are separate from
        the above (mostly `ne4`, though also includes `ne30`).

Suites with names ending in `_share` hold tests that can use the same executable,
so all of their tests need only one build. When adding a test, consider whether it can
join one of these. All tests in a shared build need the same grid, compset, and debug setting.

***Note:*** See `cime_config/tests.py` for the full list of tests in each suite.

```{ .shell .copy title="Running a Test Suite"}
cd $repo/cime/scripts
./create_test e3sm_eamxx_developer --wait
```

```{ .shell .copy title="Running a Single Test Case"}
cd $repo/cime/scripts
./create_test SMS.ne4pg2_ne4pg2.F2010-GCM --wait
```

- There are many behavioral tweaks you can make to a test case, like
changing the run length, test type, etc.
      - Most of this is not specific to EAMxx and works for any CIME case.
- This general information and much more can be found in the [CIME docs](http://esmci.github.io/cime/versions/master/html/users_guide/testing.html).

## EAMxx-specific Model Configuration

The main model-level configuration options for EAMxx are:

1. ***grids***
1. ***compsets***
1. ***testmods***

### Common EAMxx Grids[^grid_nomenclature]

- `ne4_ne4`:[^ne4-testing-only] ultra-low-resolution
- `ne4pg2_ne4pg2`:[^ne4-testing-only] ultra-low-resolution with phys grid
- `ne30_ne30`: low-resolution
- `ne30pg2_ne30pg2`: low-resolution with phys grid
- `ne1024pg2_ne1024pg2`: ultra-high-resolution with phys grid

More information about grids may be found on this [Confluence Page](https://acme-climate.atlassian.net/wiki/spaces/DOC/pages/933986549/ATM+Grid+Resolution+Summary).

### Common EAMxx Compsets

- `F2010-GCM`: v4 features (ZM, GW, SPC, C++ COSP, etc.) with default parameters, used for testing
- `F2010-MES`: same features as `F2010-GCM` with the v4 tuning, answers can change at any time
- `F2010-SCREAMv1`: V1 standard compset with EAMxx V1 atmosphere
- `FIOP-SCREAMv1-DP`: V1 with `dpxx`[^dpxx]
- `F2010-SCREAMv1-noAero`: V1 without aerosol forcing

Full info on supported compsets may be found by taking a look at the EAMxx
[`config_compsets.xml`](https://github.com/E3SM-Project/E3SM/blob/master/components/eamxx/cime_config/config_compsets.xml)
source file.

### Common EAMxx Testmods

- `small_kernels`
      - Enable smaller-granularity kernels, which can improve performance
      on some systems.
- `scream-output-preset-{i}, i = 1,..., 6`
      - 6 output presets for EAMxx
      - These turn some combination of our three output streams
      (`phys_dyn`, `phys`, and `diags`), various remaps, etc.
- `bfbhash`
      - Turns on bit-for-bit hash output.
      - See [this Confluence page](https://acme-climate.atlassian.net/wiki/spaces/NGDNA/pages/3831923056/EAMxx+BFB+hashing)
      for additional information.

!!! Abstract "Further Reading"
    Additional information about running EAMxx may be found at
    [this webpage](https://acme-climate.atlassian.net/wiki/spaces/DOC/pages/3386015745/How+To+Run+EAMxx+SCREAMv1).

### Checking the v4 Compsets

`F2010-GCM` and `F2010-MES` must have the same features and only differ in tuning parameters.
The script `components/eamxx/scripts/check-v4-physics-defaults` compares the namelists of the two
and lists any other difference. It does not need a build or a supported machine.

[^dpxx]: An EAMxx compset configuration employing doubly-periodic lateral boundary conditions.
[^grid_nomenclature]:
    See below for some additional details about ***Grid Nomenclature***
    ??? Note "Notes on Grid Nomenclature"

        <!-- markdownlint-disable-line MD046 -->
        <!-- false-positive inconsistency in fenced/indented code blocks -->
        The convention of E3SM and EAMxx is to characterize grids in terms of:
    
        - The **N**umber of spectral **E**lements (`ne<X>`) along each dimension
        (e.g., length and width) of a face of the "cubed sphere" model used to
        represent the earth.
            - That is, an `ne4_ne4` grid has 16 elements on each face of the
            cubed sphere.
            - As such, the number of elements tiling the cubed-sphere earth is
            <br>
            $N_{\text{elements}} = N_{\text{sides}}\times [\text{ne}]^2 = 6 [\text{ne}]$.
            - Note that the grid resolution may be written denoting an
            `np<X>` term
            that indicates the number of Gauss-Legendre-Lobatto nodes used to
            discretize each dimension of the spectral element.
            - For `ne<X>` grids, `np` is essentially fixed at 4 for modern E3SM,
            meaning each element is discretized on an 4$\times$4 grid.
            - Thus, the total number of GLL nodes discretizing the surface of the
            cubed sphere is
            <br>
            $N_{\text{points}} = N_{\text{elements}}$
            $\times \left([\text{np}] - 1\right)^2 + 2$

[^ne4-testing-only]: ***Note:*** The `ne4` (ultra-low resolution) grid is
intended to only be used for unit testing or debugging.

<!-- markdownlint-disable MD033 -->
<!-- html error--I'm not aware of another way to make a figure and feel like
this is helpful to have -->
<figure markdown="span">
  ![Cubed-sphere-earth](https://acme-climate.atlassian.net/wiki/download/thumbnails/34113147/NE4-SEgrid_p0000.png?version=1&modificationDate=1442089084122&cacheVersion=1&api=v2&width=564&height=564){width=250}
  <figcaption>Cubed-sphere representation of the earth depicting<br> spectral
    elements (blue boxes)<br> and Gauss-Legendre-Lobatto interpolation points
    (green dots).</figcaption>
</figure>
<!-- markdownlint-enable -->
