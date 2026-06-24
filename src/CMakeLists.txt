if(CANOP_ENABLE_SOLVER_GODUNOV_HYDRO)
  add_subdirectory(godunov_hydro)
endif()

if(CANOP_ENABLE_SOLVER_GODUNOV_FIVE_EQ)
  add_subdirectory(godunov_five_eq)
endif()
