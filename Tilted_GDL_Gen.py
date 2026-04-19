"""
Tilted perforated GDL geometry generation with Gmsh.

This module builds:
1. A perforated base block
2. An optional solid top block fused above the base
3. STL surface meshes suitable for snappyHexMesh workflows

Geometry summary
----------------
- The base uses a fixed lattice in x, y, and z
- Z-direction holes are tilted about the y-axis
- X-direction holes remain straight in x, but shift in x level-by-level
  to follow the tilted z-hole position
- Y-direction holes use a parallelogram x-z cross-section so they align
  with the tilted pattern

The code is intentionally kept functionally equivalent to the original version.
"""

import math
import gmsh


# =============================================================================
# Fixed lattice utilities
# =============================================================================

def required_Lz_for_levels(strut_thickness, gap, nz_levels):
    """
    Return the minimum height needed to fit the requested number of z-levels.

    The vertical layout uses:
    - bottom solid margin = strut_thickness
    - hole thickness = gap
    - spacing between adjacent hole levels = strut_thickness + gap
    - top solid margin = strut_thickness

    Parameters
    ----------
    strut_thickness : float
        Solid wall thickness between rows and at top/bottom boundaries.
    gap : float
        Hole size in the z-direction.
    nz_levels : int
        Number of z-levels.

    Returns
    -------
    float
        Minimum required height.
    """
    t = float(strut_thickness)
    g = float(gap)
    n = int(nz_levels)

    if t <= 0 or g <= 0:
        raise ValueError("strut_thickness and gap must be > 0")
    if n < 1:
        raise ValueError("nz_levels must be >= 1")

    pitch = t + g
    return 2.0 * t + g + (n - 1) * pitch


def _centers_symmetric_fixed_pitch(Ldim, pitch, edge_margin, hole_side):
    """
    Return equally spaced center positions symmetric about zero.

    Centers are only included if the corresponding hole fits while preserving
    at least `edge_margin` solid distance between the hole edge and the
    outer boundary.

    Parameters
    ----------
    Ldim : float
        Domain size in the current direction.
    pitch : float
        Center-to-center spacing.
    edge_margin : float
        Required solid distance from hole edge to the boundary.
    hole_side : float
        Hole size in the current direction.

    Returns
    -------
    list[float]
        Symmetric center coordinates.
    """
    max_abs_center = (Ldim / 2.0) - edge_margin - (hole_side / 2.0)
    if max_abs_center < 0:
        return []

    m_max = int(math.floor(max_abs_center / pitch + 1e-15))
    return [m * pitch for m in range(-m_max, m_max + 1)]


def _centers_from_bottom_fixed_pitch(Ldim, pitch, edge_margin, hole_side, n_levels):
    """
    Return z-center positions starting from the bottom boundary upward.

    The first center is placed so that the bottom margin equals `edge_margin`,
    and all following centers use the fixed spacing `pitch`.

    A ValueError is raised if the requested number of levels does not fit.

    Parameters
    ----------
    Ldim : float
        Total height in z.
    pitch : float
        Center-to-center spacing.
    edge_margin : float
        Minimum solid distance from hole edge to top/bottom boundaries.
    hole_side : float
        Hole size in z.
    n_levels : int
        Number of levels to place.

    Returns
    -------
    list[float]
        Z-center coordinates measured upward from z=0.
    """
    n_levels = int(n_levels)
    if n_levels <= 0:
        return []

    c0 = edge_margin + hole_side / 2.0
    c_last = c0 + (n_levels - 1) * pitch
    max_center = Ldim - edge_margin - hole_side / 2.0

    if c_last > max_center + 1e-15:
        raise ValueError(
            f"Not enough height for {n_levels} z-levels. "
            f"Increase Lz or reduce nz_levels/gap/strut."
        )

    return [c0 + k * pitch for k in range(n_levels)]


def _cleanup_after_boolean(remove_duplicates=True):
    """
    Synchronize the OCC model after boolean operations and optionally remove
    duplicate entities.
    """
    gmsh.model.occ.synchronize()
    if remove_duplicates:
        gmsh.model.occ.removeAllDuplicates()
    gmsh.model.occ.synchronize()


def _solid_volume_current_model():
    """
    Return the total volume of all 3D entities currently present in the model.
    """
    gmsh.model.occ.synchronize()
    vol = 0.0
    for dim, tag in gmsh.model.getEntities(3):
        vol += gmsh.model.occ.getMass(dim, tag)
    return vol


# =============================================================================
# STL / snappyHexMesh helper utilities
# =============================================================================

def _fuse_all_volumes_in_model():
    """
    Fuse all 3D entities into one volume where possible.

    This removes internal contact faces and usually produces a cleaner STL for
    downstream use in snappyHexMesh.

    Returns
    -------
    list[tuple[int, int]]
        The fused volume entities.
    """
    gmsh.model.occ.synchronize()
    vols = gmsh.model.getEntities(3)

    if len(vols) <= 1:
        return vols

    fused, _ = gmsh.model.occ.fuse(
        objectDimTags=[vols[0]],
        toolDimTags=vols[1:],
        removeObject=True,
        removeTool=True,
    )
    gmsh.model.occ.synchronize()
    gmsh.model.occ.removeAllDuplicates()
    gmsh.model.occ.synchronize()

    return fused


def _set_snappy_friendly_surface_mesh(mesh_size):
    """
    Configure Gmsh to generate a robust triangular surface mesh for STL export.

    Notes
    -----
    - Disables hidden local refinement
    - Keeps linear elements for STL
    - Uses a robust 2D meshing algorithm
    - Enables optimization for improved triangle quality
    """
    gmsh.option.setNumber("Mesh.RandomFactor", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    gmsh.option.setNumber("Mesh.Smoothing", 10)


def _sanity_check_units(Lx, Ly, Lz, t, g):
    """
    Catch obviously inconsistent parameter scales.

    This helps detect common mistakes such as writing `50-6`
    instead of `50e-6`.
    """
    min_dim = min(float(Lx), float(Ly), float(Lz))
    if t > min_dim or g > min_dim:
        raise ValueError(
            f"Parameters look inconsistent: strut_thickness={t}, gap={g}, "
            f"block min dimension={min_dim}. Did you mean e-6?"
        )


def _apply_scale(v, s):
    """
    Apply a scalar export factor to a numeric value.
    """
    return float(v) * float(s)


def _pick_surface_mesh_size(mesh_size_scaled, Lx_eff, Ly_eff, Lz_eff):
    """
    Choose the STL triangle size based only on the perforated base dimensions.

    This keeps the perforated region consistent between the base-only export
    and the base+top export.
    """
    if mesh_size_scaled is None:
        return min(Lx_eff, Ly_eff, Lz_eff) / 40.0
    return mesh_size_scaled


# =============================================================================
# Topology checks
# =============================================================================

def _boundary_faces_of_volumes(vol_dimtags):
    """
    Return all boundary faces of the given volume entities.
    """
    faces = gmsh.model.getBoundary(vol_dimtags, oriented=False, recursive=False)
    return [(d, t) for (d, t) in faces if d == 2]


def _edge_counts_of_faces(face_dimtags):
    """
    Count how many boundary faces share each edge.

    For a closed 2-manifold boundary, every edge should belong to exactly 2 faces.
    """
    counts = {}
    for f in face_dimtags:
        edges = gmsh.model.getBoundary([f], oriented=False, recursive=False)
        for d, e in edges:
            if d != 1:
                continue
            counts[e] = counts.get(e, 0) + 1
    return counts


def check_closed_manifold(strict=True, verbose=True):
    """
    Check whether the current OCC boundary is a closed 2-manifold.

    A valid watertight boundary has:
    - no open edges (edges used by only 1 face)
    - no non-manifold edges (edges used by more than 2 faces)

    Parameters
    ----------
    strict : bool, optional
        If True, raise an error when the boundary is invalid.
    verbose : bool, optional
        If True, print a short topology summary.

    Returns
    -------
    dict
        Summary of the topology check.
    """
    gmsh.model.occ.synchronize()

    vols = gmsh.model.getEntities(3)
    if not vols:
        raise RuntimeError("No volumes in the model to check.")

    faces = _boundary_faces_of_volumes(vols)
    if not faces:
        raise RuntimeError("No boundary faces found for volumes (unexpected).")

    edge_counts = _edge_counts_of_faces(faces)

    open_edges = [e for e, c in edge_counts.items() if c == 1]
    nonmanifold_edges = [e for e, c in edge_counts.items() if c > 2]

    ok = (len(open_edges) == 0) and (len(nonmanifold_edges) == 0)

    if verbose:
        print(
            "[STL-Topology] "
            f"vols={len(vols)}, faces={len(faces)}, edges={len(edge_counts)}, "
            f"openEdges={len(open_edges)}, nonManifoldEdges={len(nonmanifold_edges)}"
        )
        if open_edges:
            print("  -> Not watertight (open edges detected).")
        if nonmanifold_edges:
            print("  -> Non-manifold boundary (edges shared by >2 faces).")

    if strict and not ok:
        raise RuntimeError(
            "Boundary is not a closed manifold. "
            f"openEdges={len(open_edges)}, nonManifoldEdges={len(nonmanifold_edges)}. "
            "Fix booleans/fusing before exporting STL."
        )

    return {
        "ok": ok,
        "nVolumes": len(vols),
        "nFaces": len(faces),
        "nUniqueEdges": len(edge_counts),
        "nOpenEdges": len(open_edges),
        "nNonManifoldEdges": len(nonmanifold_edges),
    }


# =============================================================================
# Geometry helpers
# =============================================================================

def _z_tilt_shift_x(z, z_mid, tilt_rad):
    """
    Return the x-shift of a tilted z-hole at elevation `z`.

    The z-holes are tilted about the y-axis, so their centerline follows:

        x(z) = x0 + tan(theta) * (z - z_mid)

    Parameters
    ----------
    z : float
        Current z-position.
    z_mid : float
        Mid-plane of the block.
    tilt_rad : float
        Tilt angle in radians.

    Returns
    -------
    float
        X-shift relative to the untilted centerline.
    """
    return math.tan(tilt_rad) * (z - z_mid)


def _tilted_z_clearance_in_x(gap, tilt_rad, Lz):
    """
    Return a conservative x-clearance for z-holes tilted about the y-axis.

    The hole cross-section spans `gap` in x, and the tilt adds extra sweep
    across the full height of the block.
    """
    return gap + abs(math.tan(tilt_rad)) * Lz


def _y_parallelogram_extra_x(gap, tilt_rad):
    """
    Return the additional x-span introduced by the y-hole shear.

    The y-holes are modeled with a parallelogram x-z cross-section so they
    remain aligned with the tilted z-hole pattern.
    """
    return abs(math.tan(tilt_rad)) * gap


def _add_y_parallelogram_hole(cx_level, cy0, cz, gap, Ly_cut, tilt_deg_z):
    """
    Create a y-direction hole whose x-z cross-section is a parallelogram.

    Cross-section definition
    ------------------------
    - lower and upper edges are horizontal
    - left and right edges are tilted
    - the shape is extruded along y

    The parameter `gap` is respected as:
    - vertical height in z = gap
    - top edge length = gap
    - bottom edge length = gap

    Parameters
    ----------
    cx_level : float
        X-center of the hole at the current z-level.
    cy0 : float
        Y-center of the hole.
    cz : float
        Z-center of the hole.
    gap : float
        Nominal hole size.
    Ly_cut : float
        Extrusion length in y.
    tilt_deg_z : float
        Tilt angle in degrees used to define the shear.

    Returns
    -------
    tuple[int, int]
        Volume entity `(3, tag)` for the created hole.
    """
    g = float(gap)
    theta = math.radians(float(tilt_deg_z))

    # Horizontal shear of the top edge relative to the bottom edge.
    dx = 0.5 * g * math.tan(theta)

    z0 = cz - g / 2.0
    z1 = cz + g / 2.0
    y0 = cy0 - Ly_cut / 2.0

    # Bottom edge
    x_bl = cx_level - g / 2.0 - dx
    x_br = cx_level + g / 2.0 - dx

    # Top edge
    x_tl = cx_level - g / 2.0 + dx
    x_tr = cx_level + g / 2.0 + dx

    p1 = gmsh.model.occ.addPoint(x_bl, y0, z0)
    p2 = gmsh.model.occ.addPoint(x_br, y0, z0)
    p3 = gmsh.model.occ.addPoint(x_tr, y0, z1)
    p4 = gmsh.model.occ.addPoint(x_tl, y0, z1)

    l1 = gmsh.model.occ.addLine(p1, p2)
    l2 = gmsh.model.occ.addLine(p2, p3)
    l3 = gmsh.model.occ.addLine(p3, p4)
    l4 = gmsh.model.occ.addLine(p4, p1)

    cl = gmsh.model.occ.addCurveLoop([l1, l2, l3, l4])
    face = gmsh.model.occ.addPlaneSurface([cl])

    ext = gmsh.model.occ.extrude([(2, face)], 0.0, Ly_cut, 0.0)
    vols = [(d, t) for (d, t) in ext if d == 3]
    if not vols:
        raise RuntimeError("Failed to extrude y-parallelogram hole.")

    return vols[0]


# =============================================================================
# Geometry builder
# =============================================================================

def build_perforated_base_fixed(
    *,
    Lx,
    Ly,
    Lz,
    strut_thickness,
    gap,
    nz_levels=3,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    remove_duplicates=True,
    tilt_deg_z=0.0,
    overshoot_factor=2.0,
):
    """
    Build a tilted perforated base block.

    Geometry logic
    --------------
    - Z-holes are tilted about the y-axis
    - X-holes remain straight along x, but their x-position at each z-level
      follows the tilted z-hole centerline
    - Y-holes use a parallelogram x-z cross-section:
        - top and bottom edges are horizontal
        - left and right edges are tilted
      and their x-position also follows the same z-level shift

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap : float
        Nominal hole size.
    nz_levels : int, optional
        Number of z-levels.
    hole_dirs : iterable[str], optional
        Active hole directions. Valid entries are "x", "y", "z".
    auto_adjust_Lz : bool, optional
        Replace input Lz with the exact required lattice height.
    remove_duplicates : bool, optional
        Remove duplicate OCC entities after boolean operations.
    tilt_deg_z : float, optional
        Tilt angle in degrees for z-holes about the y-axis.
    overshoot_factor : float, optional
        Multiplier used to enlarge cutting volumes so they fully pass through
        the base even after tilt and translation.

    Returns
    -------
    tuple
        (
            cut_volumes,
            (effective_Lx, effective_Ly, effective_Lz)
        )
    """
    if Lx <= 0 or Ly <= 0 or Lz <= 0:
        raise ValueError("Lx, Ly, Lz must be > 0")

    t = float(strut_thickness)
    g = float(gap)

    if t <= 0 or g <= 0:
        raise ValueError("strut_thickness and gap must be > 0")

    nz_levels = int(nz_levels)
    if nz_levels < 1:
        raise ValueError("nz_levels must be >= 1")

    _sanity_check_units(Lx, Ly, Lz, t, g)

    pitch = t + g
    tilt_rad_z = math.radians(float(tilt_deg_z))

    if auto_adjust_Lz:
        Lz = required_Lz_for_levels(t, g, nz_levels)

    z_mid = Lz / 2.0

    # Conservative x-clearance must account for:
    # 1) z-hole sweep caused by tilt
    # 2) x-widening introduced by the y-hole parallelogram shear
    x_clear = max(
        _tilted_z_clearance_in_x(g, tilt_rad_z, Lz),
        g + _y_parallelogram_extra_x(g, tilt_rad_z),
    )
    y_clear = g

    # Create the solid base block.
    base_tag = gmsh.model.occ.addBox(-Lx / 2.0, -Ly / 2.0, 0.0, Lx, Ly, Lz)

    # Base lattice centers before tilt-induced x-shift is applied.
    x_centers0 = _centers_symmetric_fixed_pitch(Lx, pitch, t, x_clear)
    y_centers0 = _centers_symmetric_fixed_pitch(Ly, pitch, t, y_clear)
    z_centers = _centers_from_bottom_fixed_pitch(Lz, pitch, t, g, nz_levels)

    dirs = {d.lower() for d in hole_dirs}
    voids = []

    # Oversized cutting volumes ensure full subtraction after transforms.
    extra = overshoot_factor * max(Lx, Ly, Lz)
    Lx_cut = Lx + 2.0 * extra
    Ly_cut = Ly + 2.0 * extra
    Lz_cut = Lz + 2.0 * extra

    # Z-holes: straight boxes first, then rotated about the y-axis.
    if "z" in dirs:
        for cx0 in x_centers0:
            for cy0 in y_centers0:
                ztag = gmsh.model.occ.addBox(
                    cx0 - g / 2.0,
                    cy0 - g / 2.0,
                    z_mid - Lz_cut / 2.0,
                    g,
                    g,
                    Lz_cut,
                )
                if abs(tilt_rad_z) > 1e-15:
                    gmsh.model.occ.rotate(
                        [(3, ztag)],
                        cx0,
                        cy0,
                        z_mid,
                        0.0,
                        1.0,
                        0.0,
                        tilt_rad_z,
                    )
                voids.append((3, ztag))

    # X and Y holes are generated level-by-level so their x-position tracks
    # the tilted z-hole centerline at each z elevation.
    for cz in z_centers:
        shift_x = _z_tilt_shift_x(cz, z_mid, tilt_rad_z)

        # X-holes: straight along x, shifted in x at this level.
        if "x" in dirs:
            for cx0 in x_centers0:
                for cy0 in y_centers0:
                    cx_level = cx0 + shift_x
                    xtag = gmsh.model.occ.addBox(
                        -Lx_cut / 2.0,
                        cy0 - g / 2.0,
                        cz - g / 2.0,
                        Lx_cut,
                        g,
                        g,
                    )
                    gmsh.model.occ.translate([(3, xtag)], cx_level, 0.0, 0.0)
                    voids.append((3, xtag))

        # Y-holes: parallelogram x-z cross-section, extruded along y.
        if "y" in dirs:
            for cx0 in x_centers0:
                for cy0 in y_centers0:
                    cx_level = cx0 + shift_x
                    vol = _add_y_parallelogram_hole(
                        cx_level=cx_level,
                        cy0=cy0,
                        cz=cz,
                        gap=g,
                        Ly_cut=Ly_cut,
                        tilt_deg_z=tilt_deg_z,
                    )
                    voids.append(vol)

    gmsh.model.occ.synchronize()

    # Fuse all voids before cutting to reduce internal overlaps between hole volumes.
    if voids:
        if len(voids) > 1:
            fused_voids, _ = gmsh.model.occ.fuse(
                objectDimTags=[voids[0]],
                toolDimTags=voids[1:],
                removeObject=True,
                removeTool=True,
            )
        else:
            fused_voids = voids

        gmsh.model.occ.synchronize()

        cut_vols, _ = gmsh.model.occ.cut(
            objectDimTags=[(3, base_tag)],
            toolDimTags=fused_voids,
            removeObject=True,
            removeTool=True,
        )
    else:
        cut_vols = [(3, base_tag)]

    _cleanup_after_boolean(remove_duplicates=remove_duplicates)
    return cut_vols, (float(Lx), float(Ly), float(Lz))


# =============================================================================
# Public STL export functions
# =============================================================================

def make_perforated_only_stl(
    *,
    Lx,
    Ly,
    Lz,
    strut_thickness,
    gap,
    nz_levels=3,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    mesh_size=None,
    save_stl="perforated_only.stl",
    remove_duplicates=True,
    quiet=True,
    export_scale=1.0,
    strict_stl_check=True,
    tilt_deg_z=0.0,
    overshoot_factor=2.0,
):
    """
    Create an STL of the tilted perforated base only.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap : float
        Nominal hole size.
    nz_levels : int, optional
        Number of z-levels.
    hole_dirs : iterable[str], optional
        Active hole directions.
    auto_adjust_Lz : bool, optional
        Replace input Lz with the exact required lattice height.
    mesh_size : float or None, optional
        STL triangle size. If None, a default value is chosen.
    save_stl : str or None, optional
        Output STL filename.
    remove_duplicates : bool, optional
        Remove duplicate OCC entities after booleans.
    quiet : bool, optional
        Reduce Gmsh terminal output.
    export_scale : float, optional
        Scale all input dimensions before geometry creation/export.
    strict_stl_check : bool, optional
        Require a watertight manifold boundary before export.
    tilt_deg_z : float, optional
        Tilt angle in degrees for the z-hole family.
    overshoot_factor : float, optional
        Multiplier used to enlarge cutting volumes.
    """
    Lx_s = _apply_scale(Lx, export_scale)
    Ly_s = _apply_scale(Ly, export_scale)
    Lz_s = _apply_scale(Lz, export_scale)
    t_s = _apply_scale(strut_thickness, export_scale)
    g_s = _apply_scale(gap, export_scale)
    ms_s = None if mesh_size is None else _apply_scale(mesh_size, export_scale)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 3)
        gmsh.model.add("perforated_only")

        _, (Lx_eff, Ly_eff, Lz_eff) = build_perforated_base_fixed(
            Lx=Lx_s,
            Ly=Ly_s,
            Lz=Lz_s,
            strut_thickness=t_s,
            gap=g_s,
            nz_levels=nz_levels,
            hole_dirs=hole_dirs,
            auto_adjust_Lz=auto_adjust_Lz,
            remove_duplicates=remove_duplicates,
            tilt_deg_z=tilt_deg_z,
            overshoot_factor=overshoot_factor,
        )

        _fuse_all_volumes_in_model()
        check_closed_manifold(strict=strict_stl_check, verbose=True)

        # Compute porosity from current solid volume versus full outer volume.
        V_full = Lx_eff * Ly_eff * Lz_eff
        V_solid = _solid_volume_current_model()
        V_void = V_full - V_solid
        porosity_raw = (V_void / V_full) if V_full > 0 else 0.0
        porosity = max(0.0, min(1.0, porosity_raw))

        ms_s = _pick_surface_mesh_size(ms_s, Lx_eff, Ly_eff, Lz_eff)
        _set_snappy_friendly_surface_mesh(ms_s)

        gmsh.model.mesh.generate(2)

        if save_stl:
            gmsh.write(save_stl)

        print(
            f"[Porosity] V_full={V_full:.9g}, V_solid={V_solid:.9g}, V_void={V_void:.9g}, "
            f"porosity_raw={porosity_raw:.6f}, porosity_clamped={porosity:.6f}"
        )

    finally:
        gmsh.finalize()


def make_perforated_with_top_stl(
    *,
    Lx,
    Ly,
    Lz,
    strut_thickness,
    gap,
    nz_levels=3,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    top_Lx=0.0,
    top_Lz=0.0,
    mesh_size=None,
    save_stl="stacked_block.stl",
    remove_duplicates=True,
    quiet=True,
    export_scale=1.0,
    strict_stl_check=True,
    tilt_deg_z=0.0,
    overshoot_factor=2.0,
):
    """
    Create an STL of the tilted perforated base with an added solid top block.

    The perforated region uses the same triangle sizing rule as the
    base-only export.
    """
    if top_Lx <= 0 or top_Lz <= 0:
        raise ValueError("top_Lx and top_Lz must be > 0")

    Lx_s = _apply_scale(Lx, export_scale)
    Ly_s = _apply_scale(Ly, export_scale)
    Lz_s = _apply_scale(Lz, export_scale)
    t_s = _apply_scale(strut_thickness, export_scale)
    g_s = _apply_scale(gap, export_scale)
    top_Lx_s = _apply_scale(top_Lx, export_scale)
    top_Lz_s = _apply_scale(top_Lz, export_scale)
    ms_s = None if mesh_size is None else _apply_scale(mesh_size, export_scale)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 3)
        gmsh.model.add("perforated_with_top")

        cut_vols, (Lx_eff, Ly_eff, Lz_eff) = build_perforated_base_fixed(
            Lx=Lx_s,
            Ly=Ly_s,
            Lz=Lz_s,
            strut_thickness=t_s,
            gap=g_s,
            nz_levels=nz_levels,
            hole_dirs=hole_dirs,
            auto_adjust_Lz=auto_adjust_Lz,
            remove_duplicates=remove_duplicates,
            tilt_deg_z=tilt_deg_z,
            overshoot_factor=overshoot_factor,
        )

        # Add the solid top block directly above the perforated base.
        top_tag = gmsh.model.occ.addBox(
            -top_Lx_s / 2,
            -Ly_eff / 2,
            Lz_eff,
            top_Lx_s,
            Ly_eff,
            top_Lz_s,
        )
        gmsh.model.occ.synchronize()

        # Fuse the top block to the perforated base.
        gmsh.model.occ.fuse(
            objectDimTags=cut_vols,
            toolDimTags=[(3, top_tag)],
            removeObject=True,
            removeTool=True,
        )
        _cleanup_after_boolean(remove_duplicates=remove_duplicates)

        _fuse_all_volumes_in_model()
        check_closed_manifold(strict=strict_stl_check, verbose=True)

        # Compute total porosity using the full stacked outer volume.
        V_full = (Lx_eff * Ly_eff * Lz_eff) + (top_Lx_s * Ly_eff * top_Lz_s)
        V_solid = _solid_volume_current_model()
        V_void = V_full - V_solid
        porosity_raw = (V_void / V_full) if V_full > 0 else 0.0
        porosity = max(0.0, min(1.0, porosity_raw))

        ms_s = _pick_surface_mesh_size(ms_s, Lx_eff, Ly_eff, Lz_eff)
        _set_snappy_friendly_surface_mesh(ms_s)

        gmsh.model.mesh.generate(2)

        if save_stl:
            gmsh.write(save_stl)

        print(
            f"[Total Porosity] V_full={V_full:.9g}, V_solid={V_solid:.9g}, V_void={V_void:.9g}, "
            f"porosity_raw={porosity_raw:.6f}, porosity_clamped={porosity:.6f}"
        )

    finally:
        gmsh.finalize()


# =============================================================================
# Example usage
# =============================================================================

if __name__ == "__main__":
    scale = 0.05

    L1 = 20e-3 * scale
    L2 = 20e-3 *0.01
    L3 = 5e-4

    strut_thickness1 = 45e-6
    gap1 = 102e-6
    nz_levels1 = 3

    mesh_size1 = 15e-6
    export_scale_for_stl = 1.0

    hole_dirs1 = ("x", "y", "z")
    tilt_deg_z1 = 15.0

    make_perforated_with_top_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap=gap1,
        nz_levels=nz_levels1,
        hole_dirs=hole_dirs1,
        auto_adjust_Lz=True,
        top_Lx=21.55e-3 * scale,
        top_Lz=0.0003,
        mesh_size=mesh_size1,
        save_stl="stacked_block_tilted_print.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
        tilt_deg_z=tilt_deg_z1,
        overshoot_factor=2.0,
    )

    make_perforated_only_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap=gap1,
        nz_levels=nz_levels1,
        hole_dirs=hole_dirs1,
        auto_adjust_Lz=True,
        mesh_size=mesh_size1,
        save_stl="perforated_only_tilted_print.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
        tilt_deg_z=tilt_deg_z1,
        overshoot_factor=2.0,
    )