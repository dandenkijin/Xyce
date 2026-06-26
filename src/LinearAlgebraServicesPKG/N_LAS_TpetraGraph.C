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

//-------------------------------------------------------------------------
//
// Purpose        : Implementation file for Tpetra-based graph.
//
// Special Notes  : Migrated from Epetra_CrsGraph to Tpetra::CrsGraph for
//                 Trilinos 17.x compatibility.
//
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>
#include <N_UTL_FeatureTest.h>
#include <N_ERH_ErrorMgr.h>
#include <N_LAS_TpetraGraph.h>
#include <N_PDS_TpetraParMap.h>

#include <Tpetra_CrsGraph.hpp>
#include <Tpetra_Import.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMap = Tpetra::Map<LO, GO, Node>;

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::TpetraGraph
// Purpose       : Constructor with overlap map, ground map, numIndicesPerRow, and rcData
// Special Notes : Handles ground node filtering (GID=-1 entries are skipped).
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph::TpetraGraph(  const Parallel::ParMap & solution_overlap,
              const Parallel::ParMap & solution_overlap_ground,
              const std::vector<int>& numIndicesPerRow,
              const std::vector<std::vector<long long> >& rcData)
{
  const Parallel::TpetraParMap* tpetraMap =
    dynamic_cast<const Parallel::TpetraParMap*>(&solution_overlap);
  Teuchos::RCP<const TpetraMap> tpetraOverlapMap = tpetraMap->tpetraMap();

  // Convert numIndicesPerRow to ArrayView for Tpetra constructor
  // Use the map's local num elements, not the vector size (which may include ghost rows)
  // IMPORTANT: We need to create a size_t array from the int array, because Tpetra
  // expects ArrayView<const size_t> and int != size_t on 64-bit systems.
  int numLocalRows = tpetraOverlapMap->getLocalNumElements();
  std::vector<size_t> numIndicesPerRowST(numIndicesPerRow.begin(), numIndicesPerRow.begin() + numLocalRows);
  Teuchos::ArrayView<const size_t> numIndicesView(
    numIndicesPerRowST.data(),
    numIndicesPerRowST.size());
  tpetraGraph_ = Teuchos::rcp(
    new Tpetra::CrsGraph<LO,GO,Node>(tpetraOverlapMap, numIndicesView) );
  std::cerr << "DEBUG TpetraGraph: CrsGraph created, about to insert indices" << std::endl;
  pmap_ = &solution_overlap;

  for(int i = 0; i < numLocalRows; ++i)
  {
    std::vector<long long>& rcData_i = const_cast<std::vector<long long> &>(rcData[i]);
    if( solution_overlap_ground.localToGlobalIndex(i) != -1 && numIndicesPerRow[i] )
    {
      GO globalRow = solution_overlap.localToGlobalIndex(i);
      if( rcData_i[0] == -1 )
      {
        Teuchos::ArrayView<const GO> indicesView(
          reinterpret_cast<const GO*>(rcData_i.data()+1),
          numIndicesPerRow[i]-1);
        tpetraGraph_->insertGlobalIndices(globalRow, indicesView);
      }
      else
      {
        Teuchos::ArrayView<const GO> indicesView(
          reinterpret_cast<const GO*>(rcData_i.data()),
          numIndicesPerRow[i]);
        tpetraGraph_->insertGlobalIndices(globalRow, indicesView);
      }
    }
  }

  tpetraGraph_->fillComplete();
}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::TpetraGraph
// Purpose       : Constructor with map and number of entries per row
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph::TpetraGraph( const Parallel::ParMap & map, const std::vector<int>& numIndicesPerRow )
{
  const Parallel::TpetraParMap* tpetraMap =
    dynamic_cast<const Parallel::TpetraParMap*>(&map);
  Teuchos::RCP<const TpetraMap> tpetraMapRCP = tpetraMap->tpetraMap();

  // Convert int vector to size_t array for Tpetra
  int numLocalRows2 = tpetraMapRCP->getLocalNumElements();
  std::vector<size_t> numIndicesPerRowST2(numIndicesPerRow.begin(), numIndicesPerRow.begin() + numLocalRows2);
  Teuchos::ArrayView<const size_t> numIndicesView(
    numIndicesPerRowST2.data(),
    numIndicesPerRowST2.size());
  tpetraGraph_ = Teuchos::rcp(
    new Tpetra::CrsGraph<LO,GO,Node>(tpetraMapRCP, numIndicesView) );
  pmap_ = &map;
}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::TpetraGraph
// Purpose       : Constructor with map and maximum number of entries per row
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph::TpetraGraph( const Parallel::ParMap & map, int maxIndicesPerRow )
{
  const Parallel::TpetraParMap* tpetraMap =
    dynamic_cast<const Parallel::TpetraParMap*>(&map);
  Teuchos::RCP<const TpetraMap> tpetraMapRCP = tpetraMap->tpetraMap();

  tpetraGraph_ = Teuchos::rcp(
    new Tpetra::CrsGraph<LO,GO,Node>(tpetraMapRCP, maxIndicesPerRow) );
  pmap_ = &map;
}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::TpetraGraph
// Purpose       : Constructor using existing Tpetra::CrsGraph
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph::TpetraGraph( const Teuchos::RCP<Tpetra::CrsGraph<LO,GO,Node>>& graph )
  : tpetraGraph_(graph), pmap_(nullptr)
{}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::TpetraGraph
// Purpose       : Copy constructor
// Special Notes : Shares the RCP (shallow copy) — same as Epetra version.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph::TpetraGraph( const TpetraGraph& graph )
  : tpetraGraph_(graph.tpetraGraph_), pmap_(graph.pmap_)
{}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::cloneCopy
// Purpose       : Clone this graph
// Special Notes : Creates a new TpetraGraph that shares the underlying
//                 Tpetra::CrsGraph via RCP (same as Epetra version).
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph* TpetraGraph::cloneCopy() const
{
  return new TpetraGraph(*this);
}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::exportGraph
// Purpose       : Create new graph exporting values from this one
// Special Notes : Uses Tpetra::Import to copy graph to new map.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraGraph* TpetraGraph::exportGraph( const Parallel::ParMap& map ) const
{
  const Parallel::TpetraParMap* tpetraMap =
    dynamic_cast<const Parallel::TpetraParMap*>(&map);
  Teuchos::RCP<const TpetraMap> targetMap = tpetraMap->tpetraMap();
  Teuchos::RCP<const TpetraMap> sourceMap = tpetraGraph_->getMap();

  Tpetra::Import<LO,GO,Node> importer(sourceMap, targetMap);
  Tpetra::CrsGraph<LO,GO,Node> * newGraph =
    new Tpetra::CrsGraph<LO,GO,Node>(targetMap, 0);
  newGraph->doImport(*tpetraGraph_, importer, Tpetra::INSERT);
  newGraph->fillComplete();

  TpetraGraph* retGraph = new TpetraGraph(Teuchos::rcp(newGraph));
  return retGraph;
}

//-----------------------------------------------------------------------------
// Function      : TpetraGraph::fillComplete
// Purpose       : Fill-complete with separate row and column maps
// Special Notes : Tpetra takes (domainMap, rowMap) — note the swapped order
//                 compared to Epetra.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
void TpetraGraph::fillComplete( Parallel::ParMap& rowMap, Parallel::ParMap& colMap )
{
  const Parallel::TpetraParMap* tpetraRowMap =
    dynamic_cast<Parallel::TpetraParMap*>(&rowMap);
  const Parallel::TpetraParMap* tpetraColMap =
    dynamic_cast<Parallel::TpetraParMap*>(&colMap);

  const TpetraMap* rMap = tpetraRowMap->tpetraMap().getRawPtr();
  const TpetraMap* cMap = tpetraColMap->tpetraMap().getRawPtr();

  Teuchos::RCP<const TpetraMap> rMapRCP(const_cast<TpetraMap*>(rMap), false);
  Teuchos::RCP<const TpetraMap> cMapRCP(const_cast<TpetraMap*>(cMap), false);
  tpetraGraph_->fillComplete(cMapRCP, rMapRCP);
}

} // namespace Linear
} // namespace Xyce
