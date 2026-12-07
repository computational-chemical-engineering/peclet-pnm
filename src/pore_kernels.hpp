/// @file
/// @brief peclet.pnm — the ONE set of stage kernels shared by the single-rank
/// (pore_extraction.hpp) and the distributed (pore_extraction_mpi.hpp) pipelines.
///
/// Every stage kernel is templated on a small GEOMETRY POLICY that maps the owned box a rank
/// iterates over onto the field it reads (the whole periodic grid for a single rank, a
/// ghost-extended block for an MPI rank) and onto GLOBAL voxel ids (the tie-break identity that
/// makes every fixpoint decomposition-independent):
///
///   nx, ny, nz              owned box (the cells this rank iterates over and writes)
///   g                       offset of owned (0,0,0) in field coordinates (0 single-rank, the
///                           ghost width for a block)
///   cell(lx,ly,lz)          field index of FIELD coords (periodic wrap single-rank; plain for a
///                           block — ghosts hold the wrapped neighbours)
///   gid(lx,ly,lz)           global voxel id of field coords (== cell single-rank)
///   gcoord(lx,ly,lz,...)    wrapped global integer coords (the float positions come from these)
///   inOwned(ix,iy,iz)       owned coords inside the owned box? (always single-rank: a periodic
///                           neighbour IS owned; a block routes cross-block adjacency through its
///                           boundary graph instead)
///   owned(ix,iy,iz)         dense owned-box index (== cell single-rank)
///   ownedCoords(o,...)      the inverse of owned()
///   localOf(gid)            field index of a global id or -1 when it has no image in the field
///   cellAtGlobal(gx,gy,gz)  field index of (wrapped) global coords
///
/// `GridGeo` is the single-rank policy (trivial: everything is the grid itself); `BlockGeo` the
/// extended-block policy of the MPI pipeline. The MPI file adds only the halo exchanges, the
/// ownership/merge orchestration and the distributed reductions around these kernels.
///
/// Arithmetic is IDENTICAL between the two instantiations by construction (same expression, same
/// evaluation order) — that is what keeps the multi-rank results bit-exact to single-rank.
///
/// The stage kernels are split by topic into parts, in pipeline order (each part includes the one
/// before it, so this header includes the last):
///   `pore_kernels_base.hpp`     shared types, geometry policies, device stencil primitives
///   `pore_kernels_segment.hpp`  pore detection, watershed, gradient-path basins, topology
///   `pore_kernels_faces.hpp`    network-flow interface faces and per-patch throats
///   `pore_kernels_frames.hpp`   moment frames (pore and face offsets from the peak voxel)
///   `pore_kernels_flux.hpp`     throat flux, pore volume, host-side throat/pore statistics
#ifndef PECLET_PNM_PORE_KERNELS_HPP
#define PECLET_PNM_PORE_KERNELS_HPP

#include "pore_kernels_flux.hpp"  // includes the parts before it

#endif  // PECLET_PNM_PORE_KERNELS_HPP
