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
// Purpose        : Implementation file for Tpetra-based parallel map.
//
// Special Notes  : Migrated from Epetra_Map to Tpetra::Map for Trilinos 17.x
//                 compatibility.
//
// Creator       : Scott A. Hutchinson, SNL, Parallel Computational Sciences
// Creation Date : 03/08/00
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>

// ---------- Standard Includes ----------
#include <ostream>

// ----------   Xyce Includes   ----------

#include <N_PDS_Comm.h>
#include <N_PDS_TpetraParMap.h>

// ---------- Trilinos Includes ----------

#include <Teuchos_RCP.hpp>
#include <Tpetra_Map.hpp>

namespace Xyce {
namespace Parallel {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::TpetraParMap
// Purpose       : Constructor with Tpetra map (non-owning)
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraParMap::TpetraParMap(
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> & map,
  const Communicator &        aComm )
  : ParMap(aComm),
    tpetraMap_(map),
    mapOwned_(false)
{}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::TpetraParMap
// Purpose       : Constructor with Tpetra map (with ownership flag)
// Special Notes : RCP handles memory management, so mapOwned_ is informational.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/23/20
//-----------------------------------------------------------------------------
TpetraParMap::TpetraParMap(
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> & map,
  const Communicator &        aComm,
  bool                  mapOwned )
  : ParMap(aComm),
    tpetraMap_(map),
    mapOwned_(mapOwned)
{}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::~TpetraParMap
// Purpose       : Destructor
// Special Notes : RCP handles memory management automatically.
// Scope         : Public
// Creator       : Scott A. Hutchinson, SNL
// Creation Date : 03/08/00
//-----------------------------------------------------------------------------
TpetraParMap::~TpetraParMap()
{}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::clone
// Purpose       : Create a copy of the map
// Special Notes : Creates a new Tpetra::Map via copy constructor.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/21/21
//-----------------------------------------------------------------------------
TpetraParMap* TpetraParMap::clone() const
{
  return new TpetraParMap(
    Teuchos::rcp(new Tpetra::Map<LO,GO,Node>(*tpetraMap_)),
    pdsComm_, true );
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::numGlobalEntities
// Purpose       : Return the number of global elements on all processors
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/27/01
//-----------------------------------------------------------------------------
long long TpetraParMap::numGlobalEntities() const
{
  return tpetraMap_->getGlobalNumElements();
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::numLocalEntities
// Purpose       : Return the number of local elements on this processor
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/27/01
//-----------------------------------------------------------------------------
long long TpetraParMap::numLocalEntities() const
{
  return tpetraMap_->getLocalNumElements();
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::indexBase
// Purpose       : Return the index base (0 or 1)
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/27/01
//-----------------------------------------------------------------------------
int TpetraParMap::indexBase() const
{
  return tpetraMap_->getIndexBase();
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::minMyGlobalEntity
// Purpose       : Minimum globally-numbered identifier on this processor
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/27/01
//-----------------------------------------------------------------------------
long long TpetraParMap::minMyGlobalEntity() const
{
  return tpetraMap_->getMinGlobalIndex();
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::maxMyGlobalEntity
// Purpose       : Maximum globally-numbered identifier on this processor
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/27/01
//-----------------------------------------------------------------------------
long long TpetraParMap::maxMyGlobalEntity() const
{
  return tpetraMap_->getMaxGlobalIndex();
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::maxGlobalEntity
// Purpose       : Maximum globally-numbered identifier across all processors
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/27/01
//-----------------------------------------------------------------------------
long long TpetraParMap::maxGlobalEntity() const
{
  return tpetraMap_->getMaxAllGlobalIndex();
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::globalToLocalIndex
// Purpose       : Convert global index to local index
// Special Notes :
// Scope         : Public
// Creator       : Robert Hoekstra, SNL
// Creation Date : 06/6/00
//-----------------------------------------------------------------------------
int TpetraParMap::globalToLocalIndex(long long global_index) const
{
  return tpetraMap_->getLocalElement(global_index);
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::localToGlobalIndex
// Purpose       : Convert local index to global index
// Special Notes :
// Scope         : Public
// Creator       : Dave Shirley, PSSI
// Creation Date : 05/10/06
//-----------------------------------------------------------------------------
long long TpetraParMap::localToGlobalIndex(int local_index) const
{
  return tpetraMap_->getGlobalElement(local_index);
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::writeToFile
// Purpose       : Write map info to a text file
// Special Notes : Simple text format for debugging.
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 12/14/20
//-----------------------------------------------------------------------------
void TpetraParMap::writeToFile(const char * filename) const
{
  int numProcs = tpetraMap_->getComm()->getSize();
  int thisProc = tpetraMap_->getComm()->getRank();
  int masterRank = 0;

  for (int p = 0; p < numProcs; ++p)
  {
    tpetraMap_->getComm()->barrier();

    if (p == thisProc)
    {
      FILE *file = NULL;

      if (masterRank == thisProc)
      {
        file = fopen(filename, "w");
        fprintf(file, "numGlobalElements: %lld\n", (long long)tpetraMap_->getGlobalNumElements());
        fprintf(file, "indexBase: %d\n", tpetraMap_->getIndexBase());
      }
      else
        file = fopen(filename, "a");

      fprintf(file, "proc %d: numLocalElements=%d, minGID=%d, maxGID=%d\n",
              thisProc,
              tpetraMap_->getLocalNumElements(),
              tpetraMap_->getMinGlobalIndex(),
              tpetraMap_->getMaxGlobalIndex());

      fclose(file);
    }
  }
}

//-----------------------------------------------------------------------------
// Function      : TpetraParMap::print
// Purpose       : Print map info to ostream
// Special Notes :
// Scope         : Public
// Creator       : Heidi Thornquist, SNL
// Creation Date : 09/30/20
//-----------------------------------------------------------------------------
void TpetraParMap::print(std::ostream &os) const
{
  Teuchos::FancyOStream fos(Teuchos::rcpFromRef(os));
  tpetraMap_->describe(fos, Teuchos::VERB_EXTREME);
}

} // namespace Parallel
} // namespace Xyce
