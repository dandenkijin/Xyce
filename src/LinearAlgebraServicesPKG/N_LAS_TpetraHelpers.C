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



#include <Xyce_config.h>
#include <sstream>

#include <N_LAS_SystemHelpers.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_Operator.h>
#include <N_LAS_TpetraMatrix.h>
#include <N_LAS_TpetraProblem.h>
#include <N_LAS_TpetraImporter.h>
#include <N_LAS_TpetraGraph.h>
#include <N_LAS_TpetraBlockMultiVector.h>
#include <N_LAS_TpetraVector.h>

#include <Tpetra_MultiVector.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_Operator.hpp>
#include <N_PDS_TpetraParMap.h>
#include <N_LAS_TpetraHelpers.h>
#include <N_LAS_TpetraMultiVector.h>
#include <Tpetra_Map.hpp>
#include <Tpetra_Import.hpp>

#include <N_ERH_ErrorMgr.h>

namespace Xyce {
namespace Linear {

using Scalar = double;
using LO = int;
using GO = long long;
using Node = Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>;

MultiVector* createMultiVector( const Parallel::ParMap & map, int numVectors )
{
  const Parallel::TpetraParMap* t_map = dynamic_cast<const Parallel::TpetraParMap*>(&map);
  return new TpetraMultiVecImpl( *t_map, static_cast<size_t>(numVectors) );
}

MultiVector* createMultiVector( const Parallel::ParMap & map, const Parallel::ParMap & ol_map, int numVectors )
{
  return createMultiVector( map, numVectors );
}

Vector* createVector( const Parallel::ParMap & map )
{
  return new TpetraVector( map );
}

Vector* createVector( const Parallel::ParMap & map, const Parallel::ParMap & ol_map )
{
  return new TpetraVector( map, ol_map );
}

Matrix* createMatrix( const Graph* overlapGraph, const Graph* baseGraph )
{
  return new TpetraMatrix( overlapGraph, baseGraph );
}

Graph* createGraph( const Parallel::ParMap & solution_overlap,
                    const Parallel::ParMap & solution_overlap_ground,
                    const std::vector<int>& numIndicesPerRow,
                    const std::vector<std::vector<long long> >& rcData)
{
  return new TpetraGraph( solution_overlap, solution_overlap_ground, numIndicesPerRow, rcData );
}

Problem* createProblem( Matrix* A, MultiVector* x, MultiVector* b )
{
  return new TpetraProblem( A, x, b );
}

Problem* createProblem( Operator* Op, MultiVector* x, MultiVector* b )
{
  return new TpetraProblem( Op, x, b );
}

Importer* createImporter( const Parallel::ParMap & target_map, const Parallel::ParMap & source_map )
{
  return new TpetraImporter( target_map, source_map );
}

void writeToFile(const Tpetra::Operator<Scalar,LO,GO,Node>& op, std::string prefix,
                 int file_number, bool write_map)
{
  // TODO: Implement if needed for debugging
}

void writeToFile( const Tpetra::MultiVector<Scalar,LO,GO,Node>& vector, const char * filename,
                  bool useLIDs, bool mmFormat )
{
  // TODO: Implement if needed for debugging
}

TpetraTransOp::TpetraTransOp (const Teuchos::RCP<Tpetra::Operator<Scalar,LO,GO,Node> > &Op)
  : tpetraOp_(Op)
{
}

void TpetraTransOp::apply (const Tpetra::MultiVector<Scalar,LO,GO,Node> &X,
                      Tpetra::MultiVector<Scalar,LO,GO,Node> &Y,
                      Teuchos::ETransp mode,
                      Scalar alpha,
                      Scalar beta) const
{
  tpetraOp_->apply(X, Y, mode, alpha, beta);
}

} // namespace Linear
} // namespace Xyce
