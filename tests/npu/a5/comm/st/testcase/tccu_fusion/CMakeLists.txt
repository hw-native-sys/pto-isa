# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# --------------------------------------------------------------------------------

set(PTO_AUTO_CCU ON)

pto_comm_ccu_st(tccu_fusion
    collective_program_aiv.cpp collective_program.cpp
    routed_program_aiv.cpp routed_program.cpp
    HOST_SOURCES main.cc config_test.cc)
