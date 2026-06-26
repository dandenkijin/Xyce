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
// Purpose        : Implementation file for Tpetra importer interface
//
// Special Notes  : Migrated from Epetra_Import to Tpetra::Import for
//                 Trilinos 17.x compatibility.
//
// Creator       : Heidi Thornquist, SNL, Computational Sciences
// Creation Date : 12/18/20
//
//-------------------------------------------------------------------------

#include <Xyce_config.h>

// ---------- Standard Includes ----------

// ----------   Xyce Includes   ----------

#include <N_ERH_ErrorMgr.h>
#include <N_LAS_TpetraImporter.h>
#include <N_PDS_TpetraParMap.h>

// ---------- Trilinos Includes ----------

#include <Tpetra_Import.hpp>
#include <Tpetra_Map.hpp>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

using TpetraMap = Tpetra::Map<LO, GO, Node>;

using TpetraImport = Tpetra::Import<LO, GO, Node>;

  // Basic constructor with from and to maps for the importer
  TpetraImporter::TpetraImporter( const Parallel::ParMap & target_map, const Parallel::ParMap & source_map )
  : Importer( target_map, source_map )
  {
    const Parallel::TpetraParMap& t_target_map = dynamic_cast<const Parallel::TpetraParMap &>( target_map );
    const Parallel::TpetraParMap& t_source_map = dynamic_cast<const Parallel::TpetraParMap &>( source_map );

    importer_ = new TpetraImport( t_target_map.tpetraMap(), t_source_map.tpetraMap() );
  }

  // Destructor
  TpetraImporter::~TpetraImporter()
  {
    delete importer_;
  }

} // namespace Linear
} // namespace Xyce
