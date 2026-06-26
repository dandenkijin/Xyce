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

//
// test the N_LAS_BlockSystemHelpers
//
#include <Xyce_config.h>

#include <N_LAS_TpetraGraph.h>
#include <N_LAS_TpetraMultiVector.h>
#include <N_LAS_TpetraBlockMatrix.h>
#include <N_LAS_TpetraBlockVector.h>
#include <N_LAS_BlockSystemHelpers.h>
#include <N_LAS_TpetraVector.h>
#include <N_LAS_TpetraProblem.h>

#include <N_PDS_TpetraParMap.h>
#ifdef Xyce_PARALLEL_MPI
#include <N_PDS_TpetraMPIComm.h>
#include <mpi.h>
#else
#include <N_PDS_TpetraSerialComm.h>
#endif

#include <N_UTL_Math.h>
#include <N_ERH_Message.h>

#include <Tpetra_Core.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Export.hpp>
#include <Tpetra_Import.hpp>
#include <MatrixMarket_Tpetra.hpp>
#include <Amesos2.hpp>
#include <Teuchos_DefaultSerialComm.hpp>
#include <Teuchos_DefaultMpiComm.hpp>
#include <Teuchos_RCP.hpp>

#include <Amesos2.hpp>

#include <iostream>
#include <vector>

int main(int argc, char* argv[])
{
  int myPID = 0;
#ifdef Xyce_PARALLEL_MPI  
  // Initialize MPI (inside the MPIComm creation) 
  Xyce::Parallel::TpetraMPIComm comm( argc, argv );
  myPID = comm.procID();
#else
  Xyce::Parallel::TpetraSerialComm comm;
#endif

  // -----------------------------------------------------
  // Read in example HB base matrix.
  // -----------------------------------------------------

  // The memory for these objects will be deleted by the Matrix, Vector objects.

  // Get the filenames
  std::string matrixName = "hb_matrix1.mm";
  std::string rhsName = "hb_rhs1.mm";

  // Create Teuchos comm for Tpetra I/O
  Teuchos::RCP<const Teuchos::Comm<int>> teuchosComm;
#ifdef Xyce_PARALLEL_MPI
  teuchosComm = Teuchos::rcp(new Teuchos::MpiComm<int>(MPI_COMM_WORLD));
#else
  teuchosComm = Teuchos::rcp(new Teuchos::SerialComm<int>());
#endif

  // Read the first matrix in using Tpetra.
  auto A = Tpetra::MatrixMarket::Reader<Tpetra::CrsMatrix<Scalar,LO,GO,Node>>::readSparseFile(matrixName, teuchosComm);
  Teuchos::RCP<const Tpetra::Map<LO,GO,Node>> tpetraBaseMap = A->getRowMap();
  auto b = Tpetra::MatrixMarket::Reader<Tpetra::MultiVector<Scalar,LO,GO,Node>>::readDenseFile(
      rhsName, teuchosComm, tpetraBaseMap);

  // -----------------------------------------------------
  // First test non-overlapping (ghosted) maps.
  // -----------------------------------------------------

  int numBlocks = 2;
  int numMyElements = tpetraBaseMap->getLocalNumElements();
  Xyce::Parallel::TpetraParMap baseMap( Teuchos::rcp_const_cast<Tpetra::Map<LO,GO,Node>>(tpetraBaseMap), comm );

  // Create a block map for a map not including ground nodes.
  Teuchos::RCP<Xyce::Parallel::ParMap> blockMap = Xyce::Linear::createBlockParMap( numBlocks, baseMap ); 

  // Create a block vector
  Xyce::Linear::TpetraBlockVector blockVector( numBlocks, blockMap, Teuchos::rcpFromRef(baseMap) );

  // Create a block of vectors using the baseMap
  std::vector<Teuchos::RCP<Xyce::Linear::Vector> > blockVectors( numBlocks );
  for (int i=0; i<numBlocks; ++i) {
    blockVectors[i] = Teuchos::rcp( new Xyce::Linear::TpetraVector( baseMap ) );
    blockVectors[i]->putScalar( i+1.0 );  // Initialize each vector
  }

  // Copy the block of vectors into the BlockVector object.
  Xyce::Linear::copyToBlockVector( blockVectors, blockVector );

  blockVector.putScalar( numBlocks+1.0 );

  // Copy the BlockVector back into the block of vectors.
  Xyce::Linear::copyFromBlockVector( blockVector, blockVectors );
 
  // -----------------------------------------------------
  // Now test block graphs.
  // -----------------------------------------------------

  std::vector<std::vector<int> > blockPattern(2);
  blockPattern[0].resize(2);
  blockPattern[0][0] = 0; blockPattern[0][1] = 1;
  blockPattern[1].resize(2);
  blockPattern[1][0] = 0; blockPattern[1][1] = 1;

  int offset = Xyce::Linear::generateOffset( baseMap );

  Teuchos::RCP<Tpetra::CrsGraph<int,long long,Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>>> graphRef = Teuchos::rcp_const_cast<Tpetra::CrsGraph<int,long long,Tpetra::KokkosCompat::KokkosDeviceWrapperNode<Kokkos::Serial>>>(A->getCrsGraph());
  Xyce::Linear::TpetraGraph baseGraph( graphRef );

  Teuchos::RCP<Xyce::Linear::Graph> blockGraph = 
    Xyce::Linear::createBlockGraph( offset, blockPattern, *blockMap, baseGraph );
  
  // -----------------------------------------------------
  // Now test block matrices.
  // -----------------------------------------------------

  Teuchos::RCP<Xyce::Linear::BlockMatrix> blockMatrix = 
    Teuchos::rcp ( new Xyce::Linear::TpetraBlockMatrix( numBlocks, offset, blockPattern, blockGraph.get(), &baseGraph ) );
  Teuchos::RCP<Xyce::Linear::TpetraBlockMatrix> eBlockMatrix =
    Teuchos::rcp_dynamic_cast<Xyce::Linear::TpetraBlockMatrix>( blockMatrix );

  // Insert the linear system on the diagonals and zeros on the off diagonal blocks
  Xyce::Linear::TpetraMatrix origMatrix( A.get() );

  // First diagonal block
  blockMatrix->put( 0.0 ); // Zero out whole matrix
  blockMatrix->block( 0, 0 ).add( origMatrix );
  // Second diagonal block
  blockMatrix->block( 1, 1 ).add( origMatrix );

  // Create block vector RHS.
  Xyce::Linear::TpetraVector origRHS( baseMap );
  Xyce::Linear::TpetraVector origSoln( baseMap );
  // Copy data from Tpetra MultiVector b into origRHS
  Teuchos::RCP<const Tpetra::Vector<Scalar,LO,GO,Node>> bView = b->getVector(0);
  Teuchos::ArrayRCP<const Scalar> bData = bView->getData(0);
  for (int i = 0; i < numMyElements; ++i) {
    int gid = tpetraBaseMap->getGlobalElement(i);
    int lid = baseMap.globalToLocalIndex(gid);
    if (lid >= 0)
      origRHS[lid] = bData[i];
  }

  // Call update directly on the returned block
  // Don't save to temporary Vector object, because it would only be a copy.
  blockVector.putScalar( 0.0 );
  blockVector.block( 0 ).update( 1.0, origRHS );
  blockVector.block( 1 ).update(-1.0, origRHS );;

  // -----------------------------------------------------
  // Solve the block system using Amesos2 (Tpetra-based).
  // -----------------------------------------------------

  Xyce::Linear::TpetraBlockVector blockSoln( numBlocks, blockMap, Teuchos::rcpFromRef(baseMap) );
  blockSoln.putScalar( 0.0 );
  origSoln.putScalar( 0.0 );

  // Create the original problem and then the block problem using Xyce TpetraProblem wrapper
  Xyce::Linear::TpetraProblem problem( eBlockMatrix.get(), &origSoln, &origRHS );
  Xyce::Linear::TpetraProblem blockProblem( eBlockMatrix.get(), &blockSoln, &blockVector );

  // Solve the original problem using Amesos2
  Teuchos::RCP<Tpetra::CrsMatrix<Scalar,LO,GO,Node>> tpetraMatrix = Teuchos::rcp_dynamic_cast<Tpetra::CrsMatrix<Scalar,LO,GO,Node>>(Teuchos::rcpFromRef(problem.tpetraObj()));
  Teuchos::RCP<Amesos2::Solver<Tpetra::CrsMatrix<Scalar,LO,GO,Node>, Tpetra::MultiVector<Scalar,LO,GO,Node>>> solver = Amesos2::create<Tpetra::CrsMatrix<Scalar,LO,GO,Node>, Tpetra::MultiVector<Scalar,LO,GO,Node>>("Basker", tpetraMatrix);

  solver->symbolicFactorization();
  solver->numericFactorization();
  solver->solve();

  origSoln.print(Xyce::dout());

  // Solve the block problem
  Teuchos::RCP<Tpetra::CrsMatrix<Scalar,LO,GO,Node>> tpetraBlockMatrix = Teuchos::rcp_dynamic_cast<Tpetra::CrsMatrix<Scalar,LO,GO,Node>>(Teuchos::rcpFromRef(blockProblem.tpetraObj()));
  Teuchos::RCP<Amesos2::Solver<Tpetra::CrsMatrix<Scalar,LO,GO,Node>, Tpetra::MultiVector<Scalar,LO,GO,Node>>> blockSolver = Amesos2::create<Tpetra::CrsMatrix<Scalar,LO,GO,Node>, Tpetra::MultiVector<Scalar,LO,GO,Node>>("Basker", tpetraBlockMatrix);

  blockSolver->symbolicFactorization();
  blockSolver->numericFactorization();
  blockSolver->solve();

  blockSoln.print(Xyce::dout());

  return 0;

}
