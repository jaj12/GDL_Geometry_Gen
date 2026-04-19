"""
Uniform perforated geometry generation with Gmsh.

This module builds:
1. A perforated base block
2. An optional solid top block fused onto the base
3. STL surface meshes suitable for snappyHexMesh workflows

The geometry uses a fixed lattice definition:
- square holes of side length = gap
- strut thickness = strut_thickness
- pitch = gap + strut_thickness

The code is intentionally kept functionally equivalent to the original version.
"""

import math
import gmsh


# =============================================================================
# Fixed lattice utilities
# =============================================================================

def required_Lz_for_levels(strut_thickness, gap, nz_levels):
    """
    Return the minimum block height needed to fit a given number of z-levels.

    The vertical layout is:
    - bottom solid margin = strut_thickness
    - hole size = gap
    - spacing between consecutive hole levels = strut_thickness + gap
    - top solid margin = strut_thickness

    Parameters
    ----------
    strut_thickness : float
        Solid wall thickness between holes and at the outer boundary.
    gap : float
        Square hole side length.
    nz_levels : int
        Number of hole levels in the z-direction.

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
    Return evenly spaced center positions symmetric about zero.

    The spacing is fixed by `pitch`. Centers are only included if the hole
    fits while maintaining at least `edge_margin` solid distance between
    the hole edge and the outer boundary.

    Parameters
    ----------
    Ldim : float
        Total domain size in the current direction.
    pitch : float
        Center-to-center spacing.
    edge_margin : float
        Minimum solid distance from hole edge to boundary.
    hole_side : float
        Side length of the square hole.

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

    The first center is placed so that the bottom margin equals `edge_margin`,
    and all following centers use the fixed spacing `pitch`.

    A ValueError is raised if the requested number of levels does not fit.

    Parameters
    ----------
    Ldim : float
        Total height in the z-direction.
    pitch : float
        Center-to-center spacing.
    edge_margin : float
        Minimum solid distance from hole edge to top/bottom boundaries.
    hole_side : float
        Side length of the square hole.
    n_levels : int
        Number of levels to place.

    Returns
    -------
    list[float]
        Center coordinates measured from z=0 upward.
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

    This is useful after cut/fuse operations to keep the CAD model clean.
    """
    gmsh.model.occ.synchronize()
    if remove_duplicates:
        gmsh.model.occ.removeAllDuplicates()
    gmsh.model.occ.synchronize()


def _solid_volume_current_model():
    """
    Return the total volume of all 3D entities currently in the model.

    Used to compute porosity by comparing the solid volume against the
    theoretical bounding-box volume.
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
    Fuse all 3D entities into a single volume where possible.

    This removes internal touching faces and usually leads to a cleaner STL,
    which is helpful for snappyHexMesh.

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
    Configure Gmsh to produce a robust triangular surface mesh for STL export.

    Notes
    -----
    - Uses deterministic settings as much as possible
    - Disables hidden size refinement from points/curvature
    - Keeps elements linear (required for STL)
    - Uses frontal-Delaunay for the 2D surface mesh
    - Enables optimization to improve triangle quality
    """
    gmsh.option.setNumber("Mesh.RandomFactor", 0)

    # Prevent automatic local refinement based on points or curvature.
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)

    # STL is a linear triangle surface format.
    gmsh.option.setNumber("Mesh.ElementOrder", 1)

    # Frontal-Delaunay for robust triangle generation.
    gmsh.option.setNumber("Mesh.Algorithm", 6)

    # Do not recombine into quads.
    gmsh.option.setNumber("Mesh.RecombineAll", 0)

    # Improve triangle quality without modifying CAD geometry.
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    gmsh.option.setNumber("Mesh.Smoothing", 10)


def _sanity_check_units(Lx, Ly, Lz, t, g):
    """
    Catch obviously inconsistent parameter scales.

    This helps detect common input mistakes such as writing `50-6`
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
    Apply a scalar export factor to a value.
    """
    return float(v) * float(s)


def _pick_surface_mesh_size(mesh_size_scaled, Lx_eff, Ly_eff, Lz_eff):
    """
    Choose the STL surface triangle size.

    Important
    ---------
    The default mesh size is based only on the perforated base dimensions.
    This ensures that `perforated_only` and `with_top` generate identical
    triangle sizing in the perforated region when the same `mesh_size`
    is used.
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

    For a closed 2-manifold:
    - every boundary edge should belong to exactly 2 faces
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
    Check whether the current OCC volume boundary is a closed 2-manifold.

    Definitions
    -----------
    - open edge: edge belongs to only 1 face -> not watertight
    - non-manifold edge: edge belongs to more than 2 faces -> problematic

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
# Geometry builders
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
):
    """
    Build a perforated base block using a fixed lattice definition.

    Geometry definition
    -------------------
    - hole size = gap x gap
    - strut thickness = strut_thickness
    - pitch = gap + strut_thickness

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap : float
        Square hole side length.
    nz_levels : int, optional
        Number of hole levels in z.
    hole_dirs : iterable[str], optional
        Hole extrusion directions to include. Valid entries are "x", "y", "z".
    auto_adjust_Lz : bool, optional
        If True, overwrite `Lz` with the exact required value for `nz_levels`.
    remove_duplicates : bool, optional
        If True, remove duplicate OCC entities after boolean operations.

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

    if auto_adjust_Lz:
        Lz = required_Lz_for_levels(t, g, nz_levels)

    pitch = t + g
    edge = t
    s = g  # square hole side length

    # Create the solid base block.
    base_tag = gmsh.model.occ.addBox(-Lx / 2, -Ly / 2, 0.0, Lx, Ly, Lz)

    # Compute allowed center positions for holes.
    x_centers = _centers_symmetric_fixed_pitch(Lx, pitch, edge, s)
    y_centers = _centers_symmetric_fixed_pitch(Ly, pitch, edge, s)
    z_centers = _centers_from_bottom_fixed_pitch(Lz, pitch, edge, s, nz_levels)

    holes = []
    dirs = {d.lower() for d in hole_dirs}

    # Holes extruded in x-direction.
    if "x" in dirs and y_centers and z_centers:
        for cy in y_centers:
            for cz in z_centers:
                tag = gmsh.model.occ.addBox(-Lx / 2, cy - s / 2, cz - s / 2, Lx, s, s)
                holes.append((3, tag))

    # Holes extruded in y-direction.
    if "y" in dirs and x_centers and z_centers:
        for cx in x_centers:
            for cz in z_centers:
                tag = gmsh.model.occ.addBox(cx - s / 2, -Ly / 2, cz - s / 2, s, Ly, s)
                holes.append((3, tag))

    # Holes extruded in z-direction.
    if "z" in dirs and x_centers and y_centers:
        for cx in x_centers:
            for cy in y_centers:
                tag = gmsh.model.occ.addBox(cx - s / 2, cy - s / 2, 0.0, s, s, Lz)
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
):
    """
    Create an STL of the perforated base only.

    The surface triangle size is determined using only the perforated base
    dimensions so that this geometry is meshed consistently with
    `make_perforated_with_top_stl`.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap : float
        Square hole side length.
    nz_levels : int, optional
        Number of z-levels.
    hole_dirs : iterable[str], optional
        Active hole directions.
    auto_adjust_Lz : bool, optional
        Replace input Lz by the exact required height for the chosen lattice.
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
        Require a watertight, manifold boundary before export.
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
        )

        _fuse_all_volumes_in_model()
        check_closed_manifold(strict=strict_stl_check, verbose=True)

        # Compute porosity from current solid volume versus full outer volume.
        V_full = Lx_eff * Ly_eff * Lz_eff
        V_solid = _solid_volume_current_model()
        V_void = V_full - V_solid
        porosity_raw = (V_void / V_full) if V_full > 0 else 0.0
        porosity = max(0.0, min(1.0, porosity_raw))

        # Important: mesh size depends only on perforated base dimensions.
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
):
    """
    Create an STL of the perforated base with an added solid top block.

    The perforated region uses the same triangle sizing rule as
    `make_perforated_only_stl`.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Base block dimensions.
    strut_thickness : float
        Solid wall thickness.
    gap : float
        Square hole side length.
    nz_levels : int, optional
        Number of z-levels.
    hole_dirs : iterable[str], optional
        Active hole directions.
    auto_adjust_Lz : bool, optional
        Replace input Lz by the exact required height for the chosen lattice.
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
        Require a watertight, manifold boundary before export.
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

        # Fuse top and base into one connected geometry.
        gmsh.model.occ.fuse(
            objectDimTags=cut_vols,
            toolDimTags=[(3, top_tag)],
            removeObject=True,
            removeTool=True,
        )
        _cleanup_after_boolean(remove_duplicates=remove_duplicates)

        _fuse_all_volumes_in_model()
        check_closed_manifold(strict=strict_stl_check, verbose=True)

        # Compute total porosity using the full stacked bounding volume.
        V_full = (Lx_eff * Ly_eff * Lz_eff) + (top_Lx_s * Ly_eff * top_Lz_s)
        V_solid = _solid_volume_current_model()
        V_void = V_full - V_solid
        porosity_raw = (V_void / V_full) if V_full > 0 else 0.0
        porosity = max(0.0, min(1.0, porosity_raw))

        # Important: mesh size depends only on perforated base dimensions.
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
    L2 = 20e-3 * scale
    L3 = 2e-3

    strut_thickness1 = 45e-6
    gap1 = 102e-6
    nz_levels1 = 3

    # Using the exact same mesh size in both exports ensures the same
    # triangle sizing rule in the perforated region.
    mesh_size1 = 15e-6

    # Set to 1000.0 if snappyHexMesh uses a global scale of 0.001.
    export_scale_for_stl = 1.0

    make_perforated_with_top_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap=gap1,
        nz_levels=nz_levels1,
        hole_dirs=("x", "y", "z"),
        auto_adjust_Lz=True,
        top_Lx=21.55e-3 * scale,
        top_Lz=0.0003,
        mesh_size=mesh_size1,
        save_stl="stacked_block_80.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
    )

    make_perforated_only_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap=gap1,
        nz_levels=nz_levels1,
        hole_dirs=("x", "y", "z"),
        auto_adjust_Lz=True,
        mesh_size=mesh_size1,
        save_stl="perforated_only_80.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
    )