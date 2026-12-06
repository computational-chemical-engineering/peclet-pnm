#ifndef PECLET_PNM_MORSE_COMM_HPP
#define PECLET_PNM_MORSE_COMM_HPP
/// Morse route: ONE communication policy, serial or MPI, so every stage is
/// written once. Serial = one rank, every collective the identity. Included only by
/// src/morse/stages.cpp. Collectives (Allreduce, allgatherv, alltoallv), the ORB block of this
/// rank (core's BlockDecomposer: the whole grid on one rank) and the g = 1 periodic halo of a
/// block field (core's GridHalo under MPI; the serial policy wraps the one block onto itself).

#include <array>
#include <cstdint>
#include <cstring>
#include <Kokkos_Core.hpp>
#include <type_traits>
#include <vector>

#include "peclet/core/decomp/block_decomposer.hpp"

#ifdef PECLET_PNM_MPI
#include <mpi.h>

#include "peclet/core/halo/grid_halo.hpp"
#include "peclet/core/halo/grid_halo_topology.hpp"
#endif

namespace pnm::morse {

class Comm {
 public:
  Comm() = default;  ///< serial
#ifdef PECLET_PNM_MPI
  explicit Comm(MPI_Comm c) : mpi_(true), comm_(c) {
    MPI_Comm_rank(c, &rank_);
    MPI_Comm_size(c, &size_);
  }
#endif
  int rank() const { return rank_; }
  int size() const { return size_; }
  bool distributed() const { return mpi_; }

  double allreduceMax(double v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_)
      MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, comm_);
#endif
    return v;
  }
  long allreduceSum(long v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_)
      MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_LONG, MPI_SUM, comm_);
#endif
    return v;
  }
  long allreduceMax(long v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_)
      MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_LONG, MPI_MAX, comm_);
#endif
    return v;
  }

  long allreduceMin(long v) const { return -allreduceMax(-v); }
  /// Element-wise sum over ranks, in place (one Allreduce).
  void allreduceSum(std::vector<long>& v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_ && !v.empty())
      MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_LONG, MPI_SUM, comm_);
#else
    (void)v;
#endif
  }
  /// Element-wise double sum over ranks, in place (one Allreduce; P11's moment sums).
  void allreduceSum(std::vector<double>& v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_ && !v.empty())
      MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_DOUBLE, MPI_SUM, comm_);
#else
    (void)v;
#endif
  }
  /// Elementwise max / min in place (exact reductions: rank-count independent).
  void allreduceMax(std::vector<double>& v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_ && !v.empty())
      MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_DOUBLE, MPI_MAX, comm_);
#else
    (void)v;
#endif
  }
  void allreduceMin(std::vector<long>& v) const {
#ifdef PECLET_PNM_MPI
    if (mpi_ && !v.empty())
      MPI_Allreduce(MPI_IN_PLACE, v.data(), int(v.size()), MPI_LONG, MPI_MIN, comm_);
#else
    (void)v;
#endif
  }

  /// This rank's ORB block of a global (x, y, z) grid: first cell and cell count per axis (the
  /// partition of pnm.mpi_block, flow and dem). One rank: the whole grid.
  void block(std::array<int, 3> gdims, std::array<int, 3>& origin, std::array<int, 3>& size) const {
    peclet::core::decomp::BlockDecomposer<3> dec(
        static_cast<std::size_t>(size_), peclet::core::IVec<3>{gdims[0], gdims[1], gdims[2]});
    for (int a = 0; a < 3; ++a) {
      origin[a] = static_cast<int>(dec.origins()[std::size_t(rank_)][a]);
      size[a] = static_cast<int>(dec.sizes()[std::size_t(rank_)][a]);
    }
  }
#ifdef PECLET_PNM_MPI
  MPI_Comm mpiComm() const { return comm_; }
#endif

  /// Concatenation of every rank's vector in rank order (trivially copyable T, as bytes).
  template <class T>
  std::vector<T> allgatherv(const std::vector<T>& mine) const {
    static_assert(std::is_trivially_copyable_v<T>);
#ifdef PECLET_PNM_MPI
    if (mpi_) {
      int nb = int(mine.size() * sizeof(T));
      std::vector<int> cnt(size_), off(size_ + 1, 0);
      MPI_Allgather(&nb, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm_);
      for (int r = 0; r < size_; ++r)
        off[r + 1] = off[r] + cnt[r];
      std::vector<T> all(off[size_] / sizeof(T));
      MPI_Allgatherv(mine.data(), nb, MPI_BYTE, all.data(), cnt.data(), off.data(), MPI_BYTE,
                     comm_);
      return all;
    }
#endif
    return mine;
  }

  /// send[r] goes to rank r; returns recv[r] = what rank r sent here.
  template <class T>
  std::vector<std::vector<T>> alltoallv(const std::vector<std::vector<T>>& send) const {
    static_assert(std::is_trivially_copyable_v<T>);
#ifdef PECLET_PNM_MPI
    if (mpi_) {
      std::vector<int> sc(size_), rc(size_), so(size_ + 1, 0), ro(size_ + 1, 0);
      for (int r = 0; r < size_; ++r)
        sc[r] = int(send[r].size() * sizeof(T));
      MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm_);
      for (int r = 0; r < size_; ++r) {
        so[r + 1] = so[r] + sc[r];
        ro[r + 1] = ro[r] + rc[r];
      }
      std::vector<unsigned char> sb(so[size_]), rb(ro[size_]);
      for (int r = 0; r < size_; ++r)
        if (sc[r])
          std::memcpy(sb.data() + so[r], send[r].data(), sc[r]);
      MPI_Alltoallv(sb.data(), sc.data(), so.data(), MPI_BYTE, rb.data(), rc.data(), ro.data(),
                    MPI_BYTE, comm_);
      std::vector<std::vector<T>> recv(size_);
      for (int r = 0; r < size_; ++r) {
        recv[r].resize(rc[r] / sizeof(T));
        if (rc[r])
          std::memcpy(recv[r].data(), rb.data() + ro[r], rc[r]);
      }
      return recv;
    }
#endif
    return send;
  }

 private:
  bool mpi_ = false;
  int rank_ = 0, size_ = 1;
#ifdef PECLET_PNM_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
#endif
};

/// The g = 1 periodic ghost ring of a block field on the extended box (inner + 2 per axis, x
/// fastest: ext index (lz ey + ly) ex + lx, owned (ix, iy, iz) at (ix + 1, iy + 1, iz + 1)).
/// MPI: core's GridHalo on the ORB block (full 26-neighbour ring, periodic on every axis). Serial:
/// the block is the whole grid and its ghosts are its own wrapped cells.
template <class T, class MemSpace>
class BlockHalo {
 public:
  BlockHalo(const Comm& comm, std::array<int, 3> gdims) : comm_(comm), gd_(gdims) {
    comm.block(gdims, org_, sz_);
#ifdef PECLET_PNM_MPI
    if (comm.distributed()) {
      peclet::core::decomp::BlockDecomposer<3> dec(
          static_cast<std::size_t>(comm.size()),
          peclet::core::IVec<3>{gdims[0], gdims[1], gdims[2]});
      topo_.buildTopology(dec, comm.rank(), 1, {true, true, true}, comm.mpiComm());
      halo_.init(topo_);
    }
#endif
  }
  std::array<int, 3> origin() const { return org_; }  ///< owned block's first global cell
  std::array<int, 3> size() const { return sz_; }     ///< owned cells per axis
  std::array<int, 3> ext() const { return {sz_[0] + 2, sz_[1] + 2, sz_[2] + 2}; }
  long numExt() const { return long(sz_[0] + 2) * (sz_[1] + 2) * (sz_[2] + 2); }

  void exchange(const Kokkos::View<T*, MemSpace>& v) {
#ifdef PECLET_PNM_MPI
    if (comm_.distributed()) {
      halo_.exchange(v);
      return;
    }
#endif
    using Exec = typename MemSpace::execution_space;
    const int ex = sz_[0] + 2, ey = sz_[1] + 2, ez = sz_[2] + 2;
    const int nx = sz_[0], ny = sz_[1], nz = sz_[2];
    Kokkos::parallel_for(
        "morse_halo_wrap", Kokkos::RangePolicy<Exec>(0, long(ex) * ey * ez), KOKKOS_LAMBDA(long e) {
          const int lx = int(e % ex), ly = int((e / ex) % ey), lz = int(e / (long(ex) * ey));
          if (lx >= 1 && lx <= nx && ly >= 1 && ly <= ny && lz >= 1 && lz <= nz)
            return;
          const int sx = (lx - 1 + nx) % nx + 1, sy = (ly - 1 + ny) % ny + 1,
                    sz = (lz - 1 + nz) % nz + 1;
          v(e) = v((long(sz) * ey + sy) * ex + sx);
        });
    Kokkos::fence();
  }

 private:
  const Comm& comm_;
  std::array<int, 3> gd_, org_{0, 0, 0}, sz_{0, 0, 0};
#ifdef PECLET_PNM_MPI
  peclet::core::halo::GridHaloTopology<3> topo_;
  peclet::core::halo::GridHalo<T> halo_;
#endif
};

}  // namespace pnm::morse

#endif  // PECLET_PNM_MORSE_COMM_HPP
