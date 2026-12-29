# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
# --------------------------------------------------------------------------------

pto_comm_ccu_st(tccu_partition independent.cpp interleaved.cpp dependent.cpp partial.cpp materialized.cpp
    rank_reuse.cpp saved.cpp bound_later.cpp relay.cpp relay_bias.cpp)
set_property(TARGET tccu_partition_kernel PROPERTY PTO_CCU_INSTRUCTION_FUSION ON)
# Intercept calls in the test executable only, leaving the driver untouched.
target_link_options(tccu_partition PRIVATE -Wl,--wrap=aclrtMemcpy -Wl,--wrap=HcommCcuKernelLaunch)
