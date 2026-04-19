import gmsh
import math


# ----------------------------
# Fixed lattice utilities (with optional variable Z-row "gap" only)
# ----------------------------

def _is_seq(x):
    return isinstance(x, (list, tuple))


def required_Lz_for_levels(strut_thickness, gap_z_levels, nz_levels):
    """
    Minimum height to fit nz_levels rows in Z with:
      - hole thickness in Z per row = gap_z_levels[k] (float or sequence length nz_levels)
      - solid struts between rows and at top/bottom = strut_thickness
    """
    t = float(strut_thickness)
    n = int(nz_levels)
    if t <= 0:
        raise ValueError("strut_thickness must be > 0")
    if n < 1:
        raise ValueError("nz_levels must be >= 1")

    if _is_seq(gap_z_levels):
        gz = [float(x) for x in gap_z_levels]
        if len(gz) != n:
            raise ValueError("gap_z_levels length must equal nz_levels.")
        if any(x <= 0 for x in gz):
            raise ValueError("All gap_z_levels must be > 0")
        # bottom strut + sum(row thicknesses) + (n-1) inter-row struts + top strut
        return (n + 1) * t + sum(gz)

    g = float(gap_z_levels)
    if g <= 0:
        raise ValueError("gap_z_levels must be > 0")
    return (n + 1) * t + n * g


def _centers_symmetric_fixed_pitch(Ldim, pitch, edge_margin, hole_side):
    """
    Symmetric centers about 0 with fixed pitch, ensuring at least edge_margin
    of solid from hole edge to boundary.
    """
    max_abs_center = (Ldim / 2.0) - edge_margin - (hole_side / 2.0)
    if max_abs_center < 0:
        return []
    m_max = int(math.floor(max_abs_center / pitch + 1e-15))
    return [m * pitch for m in range(-m_max, m_max + 1)]


def _z_centers_from_bottom_variable_thickness(Lz, t, row_thicknesses, edge_margin=None):
    """
    Compute Z centers for rows whose *thickness in Z* can vary per row, while the
    *strut thickness* between rows is constant t.

    Enforces:
      bottom margin >= edge_margin (default: t)
      top margin    >= edge_margin (default: t)
      strut between adjacent row edges = t
    """
    t = float(t)
    if edge_margin is None:
        edge_margin = t
    edge_margin = float(edge_margin)

    th = [float(x) for x in row_thicknesses]
    if any(x <= 0 for x in th):
        raise ValueError("All row thicknesses (gap_z_levels) must be > 0")
    if len(th) == 0:
        return []

    z = [edge_margin + th[0] / 2.0]
    for k in range(1, len(th)):
        # previous half + strut + current half
        z.append(z[-1] + th[k - 1] / 2.0 + t + th[k] / 2.0)

    if z[-1] + th[-1] / 2.0 > (Lz - edge_margin) + 1e-15:
        raise ValueError(
            "Not enough height for the requested Z rows with these gap_z_levels. "
            "Increase Lz or reduce nz_levels/gap_z_levels/strut_thickness."
        )
    return z


def _cleanup_after_boolean(remove_duplicates=True):
    gmsh.model.occ.synchronize()
    if remove_duplicates:
        gmsh.model.occ.removeAllDuplicates()
    gmsh.model.occ.synchronize()


def _solid_volume_current_model():
    gmsh.model.occ.synchronize()
    vol = 0.0
    for dim, tag in gmsh.model.getEntities(3):
        vol += gmsh.model.occ.getMass(dim, tag)
    return vol


# ----------------------------
# Snappy-friendly STL helpers
# ----------------------------

def _fuse_all_volumes_in_model():
    """
    Fuse all 3D entities into one where possible.
    Removes internal contact faces -> cleaner STL for snappy.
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
    Produce cleaner triangles without smoothing CAD geometry.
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


def _sanity_check_units(Lx, Ly, Lz, t, gap_xy, gap_z_levels):
    """
    Catch common mistakes like 50-6 instead of 50e-6.
    Here:
      - gap_xy controls X/Y hole width (and XY pitch)
      - gap_z_levels controls row thicknesses in Z
    """
    min_dim = min(float(Lx), float(Ly), float(Lz))
    t = float(t)
    gap_xy = float(gap_xy)
    gz_max = max(float(x) for x in gap_z_levels) if _is_seq(gap_z_levels) else float(gap_z_levels)

    if t <= 0 or gap_xy <= 0 or gz_max <= 0:
        raise ValueError("strut_thickness, gap_xy, and gap_z_levels must be > 0")

    if t > min_dim or gap_xy > min_dim or gz_max > min_dim:
        raise ValueError(
            f"Parameters look inconsistent: strut_thickness={t}, gap_xy={gap_xy}, "
            f"gap_z_levels={gap_z_levels}, block min dimension={min_dim}. Did you mean e-6?"
        )


def _apply_scale(v, s):
    return float(v) * float(s)


def _scale_value_or_seq(v, s):
    if v is None:
        return None
    if _is_seq(v):
        return [float(x) * float(s) for x in v]
    return float(v) * float(s)


def _pick_surface_mesh_size(mesh_size_scaled, Lx_eff, Ly_eff, Lz_eff):
    """
    Always choose triangle size based ONLY on the perforated base size.
    """
    if mesh_size_scaled is None:
        return min(Lx_eff, Ly_eff, Lz_eff) / 40.0
    return mesh_size_scaled


# ----------------------------
# Watertight / manifold checks (OCC topology)
# ----------------------------

def _boundary_faces_of_volumes(vol_dimtags):
    faces = gmsh.model.getBoundary(vol_dimtags, oriented=False, recursive=False)
    return [(d, t) for (d, t) in faces if d == 2]


def _edge_counts_of_faces(face_dimtags):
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
    Checks whether the current OCC volume boundary is a closed 2-manifold.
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


# ----------------------------
# Geometry builder
# ----------------------------

def build_perforated_base_fixed(
    *,
    Lx,
    Ly,
    Lz,
    strut_thickness,
    gap,                      # planar hole width in X/Y (old meaning)
    nz_levels=3,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    gap_z_levels=None,        # NEW: per-row thickness in Z (length nz_levels) OR float
    gap_z=None,               # optional: size for vertical (Z-direction) tunnels in X/Y
    remove_duplicates=True,
):
    """
    Builds a perforated base block.

    IMPORTANT (per your requirement):
      - X/Y layout does NOT change between rows:
          same pitch in X/Y, same number of holes per row
      - Only the "gap length along Z" changes per row:
          the X/Y tunnels become rectangular in (transverse, Z): [gap_xy] x [gap_z_levels[k]]

    Definitions:
      gap (gap_xy): constant hole width in X/Y (and constant XY pitch = t + gap_xy)
      gap_z_levels: per-row hole thickness in Z for X/Y tunnels (float or sequence length nz_levels)
      gap_z: vertical tunnel width in X/Y (default: gap_xy)
    """
    if Lx <= 0 or Ly <= 0 or Lz <= 0:
        raise ValueError("Lx, Ly, Lz must be > 0")

    t = float(strut_thickness)
    if t <= 0:
        raise ValueError("strut_thickness must be > 0")

    gap_xy = float(gap)
    if gap_xy <= 0:
        raise ValueError("gap must be > 0")

    nz_levels = int(nz_levels)
    if nz_levels < 1:
        raise ValueError("nz_levels must be >= 1")

    # Gap thickness in Z per row
    if gap_z_levels is None:
        gap_z_levels = [gap_xy] * nz_levels
    elif _is_seq(gap_z_levels):
        gap_z_levels = [float(x) for x in gap_z_levels]
        if len(gap_z_levels) != nz_levels:
            raise ValueError("gap_z_levels length must equal nz_levels.")
    else:
        gap_z_levels = [float(gap_z_levels)] * nz_levels

    if any(x <= 0 for x in gap_z_levels):
        raise ValueError("All gap_z_levels must be > 0")

    _sanity_check_units(Lx, Ly, Lz, t, gap_xy, gap_z_levels)

    if auto_adjust_Lz:
        Lz = required_Lz_for_levels(t, gap_z_levels, nz_levels)

    edge = t

    base_tag = gmsh.model.occ.addBox(-Lx / 2, -Ly / 2, 0.0, Lx, Ly, Lz)

    # Fixed X/Y centers (same for all rows)
    pitch_xy = t + gap_xy
    x_centers = _centers_symmetric_fixed_pitch(Lx, pitch_xy, edge, gap_xy)
    y_centers = _centers_symmetric_fixed_pitch(Ly, pitch_xy, edge, gap_xy)

    # Variable Z centers based on per-row thickness in Z
    z_centers = _z_centers_from_bottom_variable_thickness(Lz, t, gap_z_levels, edge_margin=edge)

    holes = []
    dirs = {d.lower() for d in hole_dirs}

    # X-direction tunnels: run through X; width in Y = gap_xy; thickness in Z = gap_z_levels[k]
    if "x" in dirs and y_centers and z_centers:
        for k, cz in enumerate(z_centers):
            sz = gap_z_levels[k]
            for cy in y_centers:
                tag = gmsh.model.occ.addBox(
                    -Lx / 2,
                    cy - gap_xy / 2,
                    cz - sz / 2,
                    Lx,
                    gap_xy,
                    sz,
                )
                holes.append((3, tag))

    # Y-direction tunnels: run through Y; width in X = gap_xy; thickness in Z = gap_z_levels[k]
    if "y" in dirs and x_centers and z_centers:
        for k, cz in enumerate(z_centers):
            sz = gap_z_levels[k]
            for cx in x_centers:
                tag = gmsh.model.occ.addBox(
                    cx - gap_xy / 2,
                    -Ly / 2,
                    cz - sz / 2,
                    gap_xy,
                    Ly,
                    sz,
                )
                holes.append((3, tag))

    # Z-direction tunnels: run through Z; width in X/Y = gap_z (default gap_xy)
    if "z" in dirs and x_centers and y_centers:
        if gap_z is None:
            gap_z = gap_xy
        s = float(gap_z)
        if s <= 0:
            raise ValueError("gap_z must be > 0")

        pitch_zxy = t + s
        xz_centers = _centers_symmetric_fixed_pitch(Lx, pitch_zxy, edge, s)
        yz_centers = _centers_symmetric_fixed_pitch(Ly, pitch_zxy, edge, s)

        for cx in xz_centers:
            for cy in yz_centers:
                tag = gmsh.model.occ.addBox(cx - s / 2, cy - s / 2, 0.0, s, s, Lz)
                holes.append((3, tag))

    gmsh.model.occ.synchronize()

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


# ----------------------------
# Public functions
# ----------------------------

def make_perforated_only_stl(
    *,
    Lx,
    Ly,
    Lz,
    strut_thickness,
    gap,                      # planar XY gap (constant)
    nz_levels=3,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    gap_z_levels=None,        # NEW: per-row Z thicknesses
    gap_z=None,               # optional: vertical tunnel width
    mesh_size=None,
    save_stl="perforated_only.stl",
    remove_duplicates=True,
    quiet=True,
    export_scale=1.0,
    strict_stl_check=True,
):
    """
    Perforated base only -> STL with consistent triangle sizing.
    """
    Lx_s = _apply_scale(Lx, export_scale)
    Ly_s = _apply_scale(Ly, export_scale)
    Lz_s = _apply_scale(Lz, export_scale)
    t_s = _apply_scale(strut_thickness, export_scale)
    gap_xy_s = _apply_scale(gap, export_scale)

    gap_z_levels_s = _scale_value_or_seq(gap_z_levels, export_scale)
    gap_z_s = _scale_value_or_seq(gap_z, export_scale)

    ms_s = None if mesh_size is None else _apply_scale(mesh_size, export_scale)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 3)
        gmsh.model.add("perforated_only")

        _, (Lx_eff, Ly_eff, Lz_eff) = build_perforated_base_fixed(
            Lx=Lx_s, Ly=Ly_s, Lz=Lz_s,
            strut_thickness=t_s,
            gap=gap_xy_s,
            nz_levels=nz_levels,
            hole_dirs=hole_dirs,
            auto_adjust_Lz=auto_adjust_Lz,
            gap_z_levels=gap_z_levels_s,
            gap_z=gap_z_s,
            remove_duplicates=remove_duplicates,
        )

        _fuse_all_volumes_in_model()
        check_closed_manifold(strict=strict_stl_check, verbose=True)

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
    gap,                      # planar XY gap (constant)
    nz_levels=3,
    hole_dirs=("x", "y", "z"),
    auto_adjust_Lz=True,
    gap_z_levels=None,        # NEW: per-row Z thicknesses
    gap_z=None,               # optional: vertical tunnel width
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
    Perforated base + solid top block -> STL.
    Perforated region uses same triangle sizing rule as perforated_only.
    """
    if top_Lx <= 0 or top_Lz <= 0:
        raise ValueError("top_Lx and top_Lz must be > 0")

    Lx_s = _apply_scale(Lx, export_scale)
    Ly_s = _apply_scale(Ly, export_scale)
    Lz_s = _apply_scale(Lz, export_scale)
    t_s = _apply_scale(strut_thickness, export_scale)
    gap_xy_s = _apply_scale(gap, export_scale)

    gap_z_levels_s = _scale_value_or_seq(gap_z_levels, export_scale)
    gap_z_s = _scale_value_or_seq(gap_z, export_scale)

    top_Lx_s = _apply_scale(top_Lx, export_scale)
    top_Lz_s = _apply_scale(top_Lz, export_scale)

    ms_s = None if mesh_size is None else _apply_scale(mesh_size, export_scale)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 3)
        gmsh.model.add("perforated_with_top")

        cut_vols, (Lx_eff, Ly_eff, Lz_eff) = build_perforated_base_fixed(
            Lx=Lx_s, Ly=Ly_s, Lz=Lz_s,
            strut_thickness=t_s,
            gap=gap_xy_s,
            nz_levels=nz_levels,
            hole_dirs=hole_dirs,
            auto_adjust_Lz=auto_adjust_Lz,
            gap_z_levels=gap_z_levels_s,
            gap_z=gap_z_s,
            remove_duplicates=remove_duplicates,
        )

        top_tag = gmsh.model.occ.addBox(
            -top_Lx_s / 2, -Ly_eff / 2, Lz_eff,
            top_Lx_s, Ly_eff, top_Lz_s
        )
        gmsh.model.occ.synchronize()

        gmsh.model.occ.fuse(
            objectDimTags=cut_vols,
            toolDimTags=[(3, top_tag)],
            removeObject=True,
            removeTool=True,
        )
        _cleanup_after_boolean(remove_duplicates=remove_duplicates)

        _fuse_all_volumes_in_model()
        check_closed_manifold(strict=strict_stl_check, verbose=True)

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


# ----------------------------
# Example
# ----------------------------

if __name__ == "__main__":
    scale = 0.05
    L1 = 20e-3 * scale
    L2 = 0.5e-3
    L3 = 2e-3

    strut_thickness1 = 40e-6

    # X/Y hole width stays constant:
    gap_xy = 140e-6

    # ONLY Z thickness of the 3 rows changes:
    nz_levels1 = 3
    gap_z_levels1 = (60e-6, 120e-6, 180e-6)

    # Same mesh size for both exports:
    mesh_size1 = 15e-6
    export_scale_for_stl = 1.0  # set to 1000.0 if you keep snappy's global scale 0.001

    make_perforated_with_top_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap=gap_xy,                      # planar stays fixed
        nz_levels=nz_levels1,
        gap_z_levels=gap_z_levels1,      # <-- only Z changes per row
        hole_dirs=("x", "y", "z"),
        gap_z=gap_xy,                    # vertical tunnels (optional); default is gap_xy
        auto_adjust_Lz=True,
        top_Lx=21.55e-3 * scale,
        top_Lz=0.0003,
        mesh_size=mesh_size1,
        save_stl="stacked_block_z_78%.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
    )

    make_perforated_only_stl(
        Lx=L1,
        Ly=L2,
        Lz=L3,
        strut_thickness=strut_thickness1,
        gap=gap_xy,                      # planar stays fixed
        nz_levels=nz_levels1,
        gap_z_levels=gap_z_levels1,      # <-- only Z changes per row
        hole_dirs=("x", "y", "z"),
        gap_z=gap_xy,                    # optional
        auto_adjust_Lz=True,
        mesh_size=mesh_size1,
        save_stl="perforated_only_z_78%.stl",
        export_scale=export_scale_for_stl,
        strict_stl_check=True,
    )
