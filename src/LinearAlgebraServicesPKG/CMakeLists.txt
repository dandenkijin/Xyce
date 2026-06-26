
# -- process files for this library ------------------------------------------

# add option class sources
if ( Xyce_SHYLU )
  set ( SHYLU_SRC N_LAS_ShyLUSolver.C )
endif()

if ( Xyce_AMESOS2 )
  set ( AMESOS2_SRC N_LAS_Amesos2Solver.C )
endif()



# class source list
target_sources(XyceLib PRIVATE
      ${SHYLU_SRC}
      ${AMESOS2_SRC}
      N_LAS_BelosSolver.C
      N_LAS_SimpleSolver.C
      N_LAS_IRSolver.C
      N_LAS_AmesosSolver.C
      N_LAS_AztecOOSolver.C
      N_LAS_BlockSystemHelpers.C
      N_LAS_TpetraBlockMatrix.C
      N_LAS_TpetraBlockMultiVector.C
      N_LAS_TpetraBlockVector.C
      N_LAS_TpetraGraph.C
      N_LAS_TpetraHelpers.C
      N_LAS_TpetraImporter.C
      N_LAS_TpetraMatrix.C
      N_LAS_TpetraMultiVector.C
      N_LAS_TpetraProblem.C
      N_LAS_TpetraVector.C
      N_LAS_MatrixFreeTpetraOperator.C
      N_LAS_Builder.C
      N_LAS_HBDirectSolver.C
      N_LAS_ESDirectSolver.C
      N_LAS_PCEDirectSolver.C
      N_LAS_HBBlockJacobiPrecond.C
      N_LAS_HBBlockJacobiTpetraOperator.C
      N_LAS_ESBuilder.C
      N_LAS_PCEBuilder.C
      N_LAS_HBBuilder.C
      N_LAS_HBPrecondFactory.C
      N_LAS_HBSolverFactory.C
      N_LAS_ESSolverFactory.C
      N_LAS_PCESolverFactory.C
      N_LAS_IfpackPrecond.C
      N_LAS_FilteredMatrix.C
      N_LAS_FilteredMultiVector.C
      N_LAS_MOROperators.C
      N_LAS_Problem.C
      N_LAS_QueryUtil.C
      N_LAS_TranSolverFactory.C
      N_LAS_System.C
      N_LAS_SystemHelpers.C
      N_LAS_TrilinosPrecondFactory.C )

# add header files to project
target_include_directories(XyceLib PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
      )


# -- build requested libraries -----------------------------------------------
set ( XYCE_PACKAGE_LIBRARIES ${XYCE_PACKAGE_LIBRARIES}
      LinearAlgebraServices
      CACHE INTERNAL "X_L" )
