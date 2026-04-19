"""
Perforated geometry generation with an X-direction gap gradient using Gmsh.

This module builds:
1. A perforated base block whose X-column hole widths vary linearly
2. An optional solid top block fused above the base
3. STL surface meshes suitable for snappyHexMesh workflows

Geometry summary
----------------
- Y-direction hole size is constant: gap_y
- Z-direction hole size is constant: gap_z
- X-direction hole size varies from left to right:
      gap_x(i) = gap_x_start + i * gap_x_delta

The code is intentionally kept functionally equivalent to the original version.
"""

import math
import gmsh


# =============================================================================
# Fixed lattice utilities
# =============================================================================

def required_Lz_for_levels(strut_thickness, gap_z, nz_levels):
    """
    Return the minimum height needed to fit a given number of z-levels.

    The vertical stack uses:
    - bottom solid margin = strut_thickness
    - hole height = gap_z
    - spacing between adjacent rows = strut_thickness + gap_z
    - top solid margin = strut_thickness

    Parameters
    ----------
    strut_thickness : float
        Solid wall thickness between rows and at top/bottom boundaries.
    gap_z : float
        Hole size in the z-direction.
    nz_levels : int
        Number of hole rows in z.

    Returns
    -------
    float
        Minimum required height.
    """
    t = float(strut_thickness)
    g = float(gap_z)
    n = int(nz_levels)

    if t <= 0 or g <= 0:
        raise ValueError("strut_thickness and gap_z must be > 0")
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
        Total domain size in the current direction.
    pitch : float
        Center-to-center spacing.
    edge_margin : float
        Required solid distance from hole edge to boundary.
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
    Return center positions starting from the bottom boundary upward.

    The first center is placed so that the bottom solid margin is exactly
    `edge_margin`, and all following centers use fixed spacing `pitch`.

    A ValueError is raised if the requested number of levels does not fit.

    Parameters
    ----------
    Ldim : float
        Total height in z.
    pitch : float
        Center-to-center spacing.
    edge_margin : float
        Minimum solid distance from the hole edge to the top/bottom boundary.
    hole_side : float
        Hole size in the z-direction.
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


def _x_centers_variable_gaps_linear(
    Lx,
    strut_thickness,
    gap_x_start,
    gap_x_delta,
    edge_margin=None,
    center_pattern=True,
):
    """
    Build X-column centers from left to right with a linear hole-width gradient.

    Rules
    -----
    - The leftmost hole width is `gap_x_start`
    - Each next hole to the right increases by `gap_x_delta`
    - The solid strut thickness between neighboring hole edges is constant
      and equal to `strut_thickness`
    - Boundary margins are constrained to be at least `edge_margin`
      (default: `strut_thickness`)

    If `center_pattern=True`, the final fitted pattern is shifted as a whole so
    that the left and right outer margins are balanced as much as possible.

    Parameters
    ----------
    Lx : float
        Total domain size in x.
    strut_thickness : float
        Constant solid spacing between adjacent hole edges.
    gap_x_start : float
        Width of the leftmost x-column hole.
    gap_x_delta : float
        Increment in hole width for each step to the right.
    edge_margin : float or None, optional
        Minimum solid distance to the outer boundary. Defaults to `strut_thickness`.
    center_pattern : bool, optional
        If True, center the full fitted column pattern within the domain.

    Returns
    -------
    tuple[list[float], list[float]]
        x_centers, gap_x_list
    """
    t = float(strut_thickness)
    g0 = float(gap_x_start)
    dg = float(gap_x_delta)

    if edge_margin is None:
        edge_margin = t
    edge = float(edge_margin)

    if t <= 0 or g0 <= 0:
        raise ValueError("strut_thickness and gap_x_start must be > 0")

    x_min = -Lx / 2.0 + edge
    x_max = Lx / 2.0 - edge

    # Place the first hole against the left available region.
    g = g0
    c = x_min + g / 2.0

    if c + g / 2.0 > x_max + 1e-15:
        return [], []

    centers = [c]
    gaps = [g]

    # Keep adding columns to the right until the next one no longer fits.
    while True:
        g_next = gaps[-1] + dg
        if g_next <= 0:
            break

        c_next = centers[-1] + gaps[-1] / 2.0 + t + g_next / 2.0
        if c_next + g_next / 2.0 > x_max + 1e-15:
            break

        centers.append(c_next)
        gaps.append(g_next)

    if center_pattern and centers:
        left_margin = (centers[0] - gaps[0] / 2.0) - (-Lx / 2.0)
        right_margin = (Lx / 2.0) - (centers[-1] + gaps[-1] / 2.0)

        # Shift the whole pattern to balance left/right margins.
        shift = (right_margin - left_margin) / 2.0
        centers = [c + shift for c in centers]

        # Safety check: if the shift violates the required edge margin,
        # revert to the original placement.
        left_margin2 = (centers[0] - gaps[0] / 2.0) - (-Lx / 2.0)
        right_margin2 = (Lx / 2.0) - (centers[-1] + gaps[-1] / 2.0)
        if left_margin2 < edge - 1e-12 or right_margin2 < edge - 1e-12:
            centers = [c - shift for c in centers]

    return centers, gaps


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

    This removes internal contact faces and typically produces a cleaner STL
    for downstream use in snappyHexMesh.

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
    Configure Gmsh to generate a clean triangular surface mesh for STL export.

    Notes
    -----
    - Disables hidden local size refinement
    - Keeps linear elements for STL
    - Uses a robust 2D meshing algorithm
    - Enables mesh optimization for improved triangle quality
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


def _sanity_check_units(Lx, Ly, Lz, t, gap_y, gap_z, gap_x_start):
    """
    Catch obviously inconsistent parameter scales.

    This helps detect common mistakes such as writing `50-6`
    instead of `50e-6`.
    """
    min_dim = min(float(Lx), float(Ly), float(Lz))

    if t <= 0 or gap_y <= 0 or gap_z <= 0 or gap_x_start <= 0:
        raise ValueError("strut_thickness and all gaps must be > 0")

    if t > min_dim or gap_y > min_dim or gap_z > min_dim or gap_x_start > min_dim:
        raise ValueError(
            f"Parameters look inconsistent: t={t}, gap_y={gap_y}, gap_z={gap_z}, "
            f"gap_x_start={gap_x_start}, block min dimension={min_dim}. Did you mean e-6?"
        )


def _apply_scale(v, s):
    """
    Apply a scalar export factor to a value.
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
# Watertight / manifold checks based on OCC topology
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

    For a closed 2-manifold boundary, each edge should belong to exactly 2 faces.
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
# Geometry builder: X-gap gradient
# =============================================================================

def build_perforated_base_xgap_gradient(
    *,
    Lx,
    Ly,
    Lz,
    strut_thickness,
    gap_y,
    gap_z,
    nz_levels=3,
    gap_x_start=None,
    gap_x_delta=0.0,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    remove_duplicates=True,
    center_x_pattern=True,
):
    """
    Build a perforated base block with a linear X-direction gap gradient.

    Geometry definition
    -------------------
    - Y hole size is constant: gap_y
    - Z hole size is constant: gap_z
    - X hole size varies by column:
          gap_x(i) = gap_x_start + i * gap_x_delta

    Interpretation by tunnel direction
    ----------------------------------
    X-direction tunnels:
        Run through X, with constant cross-section (gap_y in Y, gap_z in Z)

    Y-direction tunnels:
        Run through Y, with X-size varying by column (gap_x(i)) and constant Z-size (gap_z)

    Z-direction tunnels:
        Run through Z, with X-size varying by column (gap_x(i)) and constant Y-size (gap_y)

    The number of X-columns is determined automatically from what fits within Lx
    while maintaining the required strut thickness.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness between holes and at outer boundaries.
    gap_y : float
        Constant hole size in y.
    gap_z : float
        Constant hole size in z.
    nz_levels : int, optional
        Number of z-levels.
    gap_x_start : float or None, optional
        Width of the leftmost x-column hole. If None, `gap_y` is used.
    gap_x_delta : float, optional
        Increment in x-hole width from one column to the next moving rightward.
    hole_dirs : iterable[str], optional
        Active hole directions. Valid entries are "x", "y", "z".
    auto_adjust_Lz : bool, optional
        If True, overwrite input `Lz` with the exact required height for `nz_levels`.
    remove_duplicates : bool, optional
        If True, remove duplicate OCC entities after boolean operations.
    center_x_pattern : bool, optional
        If True, center the fitted x-column pattern within the domain.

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
    gy = float(gap_y)
    gz = float(gap_z)

    if gap_x_start is None:
        gap_x_start = gy
    gx0 = float(gap_x_start)
    dgx = float(gap_x_delta)

    if t <= 0 or gy <= 0 or gz <= 0 or gx0 <= 0:
        raise ValueError("strut_thickness and gaps must be > 0")

    nz_levels = int(nz_levels)
    if nz_levels < 1:
        raise ValueError("nz_levels must be >= 1")

    _sanity_check_units(Lx, Ly, Lz, t, gy, gz, gx0)

    if auto_adjust_Lz:
        Lz = required_Lz_for_levels(t, gz, nz_levels)

    edge = t

    # Create the solid base block.
    base_tag = gmsh.model.occ.addBox(-Lx / 2, -Ly / 2, 0.0, Lx, Ly, Lz)

    # Y positions are fixed and symmetric.
    pitch_y = t + gy
    y_centers = _centers_symmetric_fixed_pitch(Ly, pitch_y, edge, gy)

    # Z positions are fixed from the bottom upward.
    pitch_z = t + gz
    z_centers = _centers_from_bottom_fixed_pitch(Lz, pitch_z, edge, gz, nz_levels)

    # X positions are determined by the variable gap pattern.
    x_centers, x_gaps = _x_centers_variable_gaps_linear(
        Lx=Lx,
        strut_thickness=t,
        gap_x_start=gx0,
        gap_x_delta=dgx,
        edge_margin=edge,
        center_pattern=center_x_pattern,
    )

    holes = []
    dirs = {d.lower() for d in hole_dirs}

    # X-direction tunnels:
    # full extent in X, constant cross-section in Y and Z.
    if "x" in dirs and y_centers and z_centers:
        for cy in y_centers:
            for cz in z_centers:
                tag = gmsh.model.occ.addBox(
                    -Lx / 2,
                    cy - gy / 2,
                    cz - gz / 2,
                    Lx,
                    gy,
                    gz,
                )
                holes.append((3, tag))

    # Y-direction tunnels:
    # full extent in Y, X-width varies by column, Z-size constant.
    if "y" in dirs and x_centers and z_centers:
        for cx, gx in zip(x_centers, x_gaps):
            for cz in z_centers:
                tag = gmsh.model.occ.addBox(
                    cx - gx / 2,
                    -Ly / 2,
                    cz - gz / 2,
                    gx,
                    Ly,
                    gz,
                )
                holes.append((3, tag))

    # Z-direction tunnels:
    # full extent in Z, X-width varies by column, Y-size constant.
    if "z" in dirs and x_centers and y_centers:
        for cx, gx in zip(x_centers, x_gaps):
            for cy in y_centers:
                tag = gmsh.model.occ.addBox(
                    cx - gx / 2,
                    cy - gy / 2,
                    0.0,
                    gx,
                    gy,
                    Lz,
                )
                holes.append((3, tag))

    gmsh.model.occ.synchronize()

    # Subtract all hole volumes from the base block.
    if holes:
        cut_vols, _ = gmsh.model.occ.cut(
            objectDimTags=[(3, base_tag)],
            toolDimTags=holes,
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
    gap_y,
    gap_z,
    nz_levels=3,
    gap_x_start=None,
    gap_x_delta=0.0,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    mesh_size=None,
    save_stl="perforated_only.stl",
    remove_duplicates=True,
    quiet=True,
    export_scale=1.0,
    strict_stl_check=True,
    center_x_pattern=True,
):
    """
    Create an STL of the perforated base only.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap_y : float
        Constant hole size in y.
    gap_z : float
        Constant hole size in z.
    nz_levels : int, optional
        Number of z-levels.
    gap_x_start : float or None, optional
        Width of the leftmost x-column hole.
    gap_x_delta : float, optional
        Increment in x-hole width from one column to the next.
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
    center_x_pattern : bool, optional
        Center the x-gradient pattern within the domain.
    """
    Lx_s = _apply_scale(Lx, export_scale)
    Ly_s = _apply_scale(Ly, export_scale)
    Lz_s = _apply_scale(Lz, export_scale)
    t_s = _apply_scale(strut_thickness, export_scale)
    gy_s = _apply_scale(gap_y, export_scale)
    gz_s = _apply_scale(gap_z, export_scale)
    gx0_s = None if gap_x_start is None else _apply_scale(gap_x_start, export_scale)
    dgx_s = _apply_scale(gap_x_delta, export_scale)
    ms_s = None if mesh_size is None else _apply_scale(mesh_size, export_scale)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 3)
        gmsh.model.add("perforated_only")

        _, (Lx_eff, Ly_eff, Lz_eff) = build_perforated_base_xgap_gradient(
            Lx=Lx_s,
            Ly=Ly_s,
            Lz=Lz_s,
            strut_thickness=t_s,
            gap_y=gy_s,
            gap_z=gz_s,
            nz_levels=nz_levels,
            gap_x_start=gx0_s,
            gap_x_delta=dgx_s,
            hole_dirs=hole_dirs,
            auto_adjust_Lz=auto_adjust_Lz,
            remove_duplicates=remove_duplicates,
            center_x_pattern=center_x_pattern,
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
    gap_y,
    gap_z,
    nz_levels=3,
    gap_x_start=None,
    gap_x_delta=0.0,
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
    center_x_pattern=True,
):
    """
    Create an STL of the perforated base with an added solid top block.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap_y : float
        Constant hole size in y.
    gap_z : float
        Constant hole size in z.
    nz_levels : int, optional
        Number of z-levels.
    gap_x_start : float or None, optional
        Width of the leftmost x-column hole.
    gap_x_delta : float, optional
        Increment in x-hole width from one column to the next.
    hole_dirs : iterable[str], optional
        Active hole directions.
    auto_adjust_Lz : bool, optional
        Replace input Lz with the exact required lattice height.
    top_Lx : float
        Top block size in x.
    top_Lz : float
        Top block size in z.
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
    center_x_pattern : bool, optional
        Center the x-gradient pattern within the domain.
    """
    if top_Lx <= 0 or top_Lz <= 0:
        raise ValueError("top_Lx and top_Lz must be > 0")

    Lx_s = _apply_scale(Lx, export_scale)
    Ly_s = _apply_scale(Ly, export_scale)
    Lz_s = _apply_scale(Lz, export_scale)
    t_s = _apply_scale(strut_thickness, export_scale)
    gy_s = _apply_scale(gap_y, export_scale)
    gz_s = _apply_scale(gap_z, export_scale)
    gx0_s = None if gap_x_start is None else _apply_scale(gap_x_start, export_scale)
    dgx_s = _apply_scale(gap_x_delta, export_scale)
    top_Lx_s = _apply_scale(top_Lx, export_scale)
    top_Lz_s = _apply_scale(top_Lz, export_scale)
    ms_s = None if mesh_size is None else _apply_scale(mesh_size, export_scale)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 3)
        gmsh.model.add("perforated_with_top")

        cut_vols, (Lx_eff, Ly_eff, Lz_eff) = build_perforated_base_xgap_gradient(
            Lx=Lx_s,
            Ly=Ly_s,
            Lz=Lz_s,
            strut_thickness=t_s,
            gap_y=gy_s,
            gap_z=gz_s,
            nz_levels=nz_levels,
            gap_x_start=gx0_s,
            gap_x_delta=dgx_s,
            hole_dirs=hole_dirs,
            auto_adjust_Lz=auto_adjust_Lz,
            remove_duplicates=remove_duplicates,
            center_x_pattern=center_x_pattern,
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
    L2 = 0.5e-3
    L3 = 2e-3

    strut_thickness1 = 40e-6

    # Constant gaps in Y and Z.
    gap_y1 = 140e-6
    gap_z1 = 140e-6
    nz_levels1 = 3

    # X-gap gradient from left (negative x) to right (positive x).
    gap_x_start1 = 40e-6
    gap_x_delta1 = 40e-6

    mesh_size1 = 15e-6

    # Set to 1000.0 if snappyHexMesh uses a global scale of 0.001.
    export_scale_for_stl = 1.0

    make_perforated_with_top_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap_y=gap_y1,
        gap_z=gap_z1,
        nz_levels=nz_levels1,
        gap_x_start=gap_x_start1,
        gap_x_delta=gap_x_delta1,
        hole_dirs=("x", "y", "z"),
        auto_adjust_Lz=True,
        top_Lx=21.55e-3 * scale,
        top_Lz=0.0003,
        mesh_size=mesh_size1,
        save_stl="stacked_block_x_87%.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
        center_x_pattern=True,
    )

    make_perforated_only_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap_y=gap_y1,
        gap_z=gap_z1,
        nz_levels=nz_levels1,
        gap_x_start=gap_x_start1,
        gap_x_delta=gap_x_delta1,
        hole_dirs=("x", "y", "z"),
        auto_adjust_Lz=True,
        mesh_size=mesh_size1,
        save_stl="perforated_only_x_87%.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
        center_x_pattern=True,
    )