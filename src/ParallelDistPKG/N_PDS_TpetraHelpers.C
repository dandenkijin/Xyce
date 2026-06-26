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
// Purpose        : Tpetra-based implementations of parallel distribution
//                  helper functions. Migrated from N_PDS_EpetraHelpers.C
//                  for Trilinos 17.x compatibility.
//
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//
//-----------------------------------------------------------------------------

#include <Xyce_config.h>

#ifdef Xyce_PARALLEL_MPI
#include <mpi.h>
#endif

#include <N_PDS_ParHelpers.h>
#include <N_PDS_TpetraHelpers.h>

#include <N_PDS_ParMap.h>
#include <N_PDS_TpetraParMap.h>

#include <N_PDS_Comm.h>
#include <N_PDS_TpetraMPIComm.h>
#include <N_PDS_TpetraSerialComm.h>

#include <Teuchos_DefaultMpiComm.hpp>
#include <Teuchos_DefaultSerialComm.hpp>
#include <Teuchos_CommHelpers.hpp>

namespace Xyce {
namespace Parallel {

//-----------------------------------------------------------------------------
// Function      : createPDSComm
// Purpose       : Creates a Communicator object.
// Special Notes :
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
Communicator* createPDSComm(int iargs, char * cargs[], Xyce::Parallel::Machine comm)
{
  Communicator* pdsComm = nullptr;

#ifdef Xyce_PARALLEL_MPI
  // Use the iargs/cargs constructor which properly initializes MPI
  pdsComm = new TpetraMPIComm(iargs, cargs);
#else
  pdsComm = new TpetraSerialComm();
#endif

  return pdsComm;
}

//-----------------------------------------------------------------------------
// Function      : createPDSParMap
// Purpose       : Creates a ParMap object based on linear algebra.
// Special Notes :
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
ParMap * createPDSParMap( long long & numGlobalEntities,
                          long long numLocalEntities,
                          const std::vector<long long> & lbMap,
                          const int index_base,
                          const Communicator & aComm )
{
  // fix for empty maps
  long long nGE = std::max(-1LL, numGlobalEntities);
  long long nLE = std::max(0LL, numLocalEntities);

  // Get the Tpetra communicator
  const Teuchos::Comm<int>& teuchosComm = aComm.teuchosComm();
  Teuchos::RCP<const Teuchos::Comm<int>> teuchosCommRcp = Teuchos::rcpFromRef(teuchosComm);

  // Build the Tpetra::Map
  Teuchos::RCP<const Tpetra::Map<int, long long>> tpetraMap;

  if (lbMap.empty()) {
    // Uniform distribution
    // Compute global count from local count if nGE < 0
    long long numGlobal = nGE;
    if (numGlobal < 0) {
      long long localCount = nLE;
      long long globalSum = 0;
      Teuchos::reduceAll<int, long long>(*teuchosCommRcp, Teuchos::REDUCE_SUM, 1, &localCount, &globalSum);
      numGlobal = globalSum;
    }
    tpetraMap = Teuchos::rcp(
      new Tpetra::Map<int, long long>(
        numGlobal, static_cast<int>(nLE), static_cast<long long>(index_base), teuchosCommRcp));
  } else {
    // User-specified GIDs
    long long numGlobal = nGE;
    Teuchos::ArrayView<const long long> gids(
      lbMap.data(), static_cast<int>(lbMap.size()));
    if (numGlobal < 0) {
      // Compute total from GIDs
      int localCount = static_cast<int>(gids.size());
      int globalSum = 0;
      Teuchos::reduceAll<int, int>(*teuchosCommRcp, Teuchos::REDUCE_SUM, 1, &localCount, &globalSum);
      numGlobal = static_cast<long long>(globalSum);
    }
    tpetraMap = Teuchos::rcp(
      new Tpetra::Map<int, long long>(
        numGlobal, gids, static_cast<long long>(index_base), teuchosCommRcp));
  }

  Communicator& nonconst_comm = const_cast<Communicator&>(aComm);
  return ( new TpetraParMap(tpetraMap, nonconst_comm, true) );
}

//-----------------------------------------------------------------------------
// Function      : createPDSParMap
// Purpose       : Creates a ParMap object based on linear algebra.
// Special Notes : let the underlying linear algebra determine the IDs
// Scope         : Public
// Creator       : Migrated for Trilinos 17.x
// Creation Date : 2026
//-----------------------------------------------------------------------------
ParMap * createPDSParMap( long long & numGlobalEntities,
                          long long numLocalEntities,
                          const int index_base,
                          const Communicator & aComm )
{
  // fix for empty maps
  long long nGE = std::max(-1LL, numGlobalEntities);
  long long nLE = std::max(0LL, numLocalEntities);

  // Get the Tpetra communicator
  const Teuchos::Comm<int>& teuchosComm = aComm.teuchosComm();
  Teuchos::RCP<const Teuchos::Comm<int>> teuchosCommRcp = Teuchos::rcpFromRef(teuchosComm);

  // Build the Tpetra::Map with uniform distribution
  Teuchos::RCP<const Tpetra::Map<int, long long>> tpetraMap =
    Teuchos::rcp(
      new Tpetra::Map<int, long long>(
        static_cast<long long>(nGE), static_cast<int>(nLE), static_cast<long long>(index_base), teuchosCommRcp));

  Communicator& nonconst_comm = const_cast<Communicator&>(aComm);
  return ( new TpetraParMap(tpetraMap, nonconst_comm, true) );
}

} // namespace Parallel
} // namespace Xyce
