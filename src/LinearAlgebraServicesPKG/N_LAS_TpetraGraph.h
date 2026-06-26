//-------------------------------------------------------------------------
//   Copyright 2002-2026 National Technology & Engineering Solutions of
//   Sandia, LLC (NTESS).  Under the terms of Contract DE-NA0003525 with
//   NTESS, the U.S. Government retains certain rights in this software.
//
//   This file is part of the Xyce(TM) Parallel Electrical Simulator.
//
//   Xyce(TM) is free software: you can redistribute it and/or modify
//   it under the terms of the GNU General Public License as published by
//   the Free Software Foundation, either version 3 of the License, or
//   (at your option) any later version.
//
//   Xyce(TM) is distributed in the hope that it will be useful,
//   but WITHOUT ANY WARRANTY; without even the implied warranty of
//   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//   GNU General Public License for more details.
//
//   You should have received a copy of the GNU General Public License
//   along with Xyce(TM).
//   If not, see <http://www.gnu.org/licenses/>.
//-------------------------------------------------------------------------

//-----------------------------------------------------------------------------
//
// Purpose        : Abstract interface to linear solver type.
//
// Special Notes  :
//
// Creator        : Heidi Thornquist, SNL
//
// Creation Date  : 06/19/20
//
//
//
//
//-----------------------------------------------------------------------------

#ifndef Xyce_N_LAS_TpetraGraph_h
#define Xyce_N_LAS_TpetraGraph_h

#include <N_LAS_fwd.h>
#include <N_PDS_fwd.h>

#include <N_LAS_Graph.h>

// ---------- Trilinos Includes ----------
#include <Kokkos_Core.hpp>
#include <Tpetra_KokkosCompat_ClassicNodeAPI_Wrapper.hpp>
#include <Teuchos_RCP.hpp>
#include <Tpetra_CrsGraph.hpp>

namespace Xyce {
namespace Linear {

// Tpetra type traits for Xyce
using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

//-----------------------------------------------------------------------------
// Class         : TpetraGraph
// Purpose       : Tpetra interface to a graph object
// Special Notes : This is necessary to define the non-zero pattern of the matrix.
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
// Modified      : Migrated from Epetra_CrsGraph to Tpetra::CrsGraph for Trilinos 17.x
//                 compatibility.
//-----------------------------------------------------------------------------
class TpetraGraph : public Graph
{

public:

  TpetraGraph(const Parallel::ParMap & solution_overlap,
              const Parallel::ParMap & solution_overlap_ground,
              const std::vector<int>& numIndicesPerRow,
              const std::vector<std::vector<long long> >& rcData);

  // Basic constructor with map and number of entries per row
  TpetraGraph( const Parallel::ParMap & map, const std::vector<int>& numIndicesPerRow );

  // Basic constructor with map and maximum number of entries per row
  TpetraGraph( const Parallel::ParMap & map, int maxIndicesPerRow );

  // Simple constructor using Tpetra::CrsGraph
  TpetraGraph( const Teuchos::RCP<Tpetra::CrsGraph<LO,GO,Node>>& graph );

  // Destructor
  virtual ~TpetraGraph() {}

  // Clone this graph
  TpetraGraph* cloneCopy() const;

  // Create new graph exporting values from this one.
  TpetraGraph* exportGraph( const Parallel::ParMap& map ) const;

  // Get the parallel map for this graph
  const Parallel::ParMap* pmap() const { return pmap_; }

  // Get the base index for this graph
  int indexBase() const
  { return tpetraGraph_->getIndexBase(); }

  // Get the maximum number of indices for any row on this processor.
  int maxNumIndices() const
  { return tpetraGraph_->getLocalMaxNumRowEntries(); }

  // Get the number of rows on this processor.
  int numLocalEntities() const
  { return tpetraGraph_->getLocalNumRows(); }

  // Get the number of nonzero entries on this processor.
  int numLocalNonzeros() const
  { return tpetraGraph_->getLocalNumEntries(); }

  long long localToGlobalRowIndex(int localIndex) const
  { return tpetraGraph_->getGlobalNumRows() > 0 ? localIndex : -1; /* use map for index lookup */ }

  long long localToGlobalColIndex(int localIndex) const
  { return tpetraGraph_->getGlobalNumCols() > 0 ? localIndex : -1; /* use map for index lookup */ }

  int globalToLocalRowIndex(long long globalIndex) const
  { return tpetraGraph_->getMap()->getLocalElement(globalIndex); }

  int globalToLocalColIndex(long long globalIndex) const
  { return tpetraGraph_->getMap()->getLocalElement(globalIndex); }

  void extractLocalRowCopy(int localRow, int length, int& numIndices, int* indices) const override
  {
    typename Tpetra::CrsGraph<LO,GO,Node>::local_inds_host_view_type view;
    tpetraGraph_->getLocalRowView(localRow, view);
    numIndices = static_cast<int>(view.size());
    for (int i = 0; i < numIndices; ++i) indices[i] = view[i];
  }

  void extractGlobalRowCopy(long long globalRow, int length, int& numIndices, long long* indices) const override
  {
    typename Tpetra::CrsGraph<LO,GO,Node>::global_inds_host_view_type view;
    tpetraGraph_->getGlobalRowView(globalRow, view);
    numIndices = static_cast<int>(view.size());
    for (int i = 0; i < numIndices; ++i) indices[i] = view[i];
  }

  void extractLocalRowView(int localRow, int& numIndices, int*& indices) const override
  {
    typename Tpetra::CrsGraph<LO,GO,Node>::local_inds_host_view_type view;
    tpetraGraph_->getLocalRowView(localRow, view);
    numIndices = static_cast<int>(view.size());
    indices = const_cast<int*>(reinterpret_cast<const int*>(view.data()));
  }

  //Accumulate off processor fill contributions if necessary
  void fillComplete()
  {
    tpetraGraph_->fillComplete();
  }

  void fillComplete( Parallel::ParMap& rowMap, Parallel::ParMap& colMap );

  const Teuchos::RCP<Tpetra::CrsGraph<LO,GO,Node>>& tpetraObj() const { return tpetraGraph_; }

  // Print the underlying object.
  void print(std::ostream &os) const
  {  tpetraGraph_->print(os); }

private:

  // Copy constructor
  TpetraGraph( const TpetraGraph& graph );

  Teuchos::RCP<Tpetra::CrsGraph<LO,GO,Node>> tpetraGraph_;
  const Parallel::ParMap* pmap_ = nullptr;

};

} // namespace Linear
} // namespace Xyce

#endif
