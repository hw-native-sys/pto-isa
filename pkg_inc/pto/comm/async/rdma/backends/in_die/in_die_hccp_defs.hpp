/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_HCCP_DEFS_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_HCCP_DEFS_HPP

#include <netinet/in.h>
#include <cstddef>
#include <cstdint>

namespace pto::comm::rdma::in_die {

// LP64 host ABI used by the dynamically loaded HCCP, TSD and runtime providers.
constexpr int kSockEagain = 128201;
constexpr int NETWORK_OFFLINE = 1;
constexpr unsigned NOTIFY = 1;
constexpr int TSD_CAPABILITY_MUTIPLE_HCCP = 6;
constexpr int RA_ACCESS_LOCAL_WRITE = 1;
constexpr int RA_ACCESS_REMOTE_WRITE = 1 << 1;
constexpr int RA_ACCESS_REMOTE_READ = 1 << 2;
constexpr int HCCP_RDMA_GDR_TMPL_MODE = 1;
constexpr int HCCP_RDMA_OP_MODE_EXT = 4;
constexpr unsigned IBV_QPT_RC = 2;
constexpr int RA_SEND_SIGNALED = 1 << 1;
constexpr unsigned RA_WR_RDMA_WRITE = 0;
constexpr unsigned RA_WR_RDMA_READ = 4;
constexpr unsigned RDMA_LITE_WC_SUCCESS = 0;

struct RaInitConfig {
    unsigned int phyId;
    unsigned int nicPosition;
    int hdcType;
    bool enableHdcAsync;
};

union HccpIpAddr {
    in_addr addr;
    in6_addr addr6;
};

struct rdev {
    unsigned int phyId;
    int family;
    HccpIpAddr localIp;
};

struct RdevInitInfo {
    int mode;
    unsigned int notifyType;
    bool enabled910aLite;
    bool disabledLiteThread;
    bool enabled2mbLite;
};

struct RaGetIfattr {
    unsigned int phyId;
    unsigned int nicPosition;
    bool isAll;
};

struct IfaddrInfo {
    HccpIpAddr ip;
    in_addr mask;
};

struct InterfaceInfo {
    int family;
    int scopeId;
    IfaddrInfo ifaddr;
    char ifname[256];
};

static_assert(sizeof(RaInitConfig) == 16 && alignof(RaInitConfig) == 4);
static_assert(offsetof(RaInitConfig, enableHdcAsync) == 12);
static_assert(sizeof(HccpIpAddr) == 16 && alignof(HccpIpAddr) == 4);
static_assert(sizeof(rdev) == 24 && alignof(rdev) == 4);
static_assert(offsetof(rdev, localIp) == 8);
static_assert(sizeof(RdevInitInfo) == 12 && alignof(RdevInitInfo) == 4);
static_assert(sizeof(RaGetIfattr) == 12 && alignof(RaGetIfattr) == 4);
static_assert(sizeof(IfaddrInfo) == 20 && alignof(IfaddrInfo) == 4);
static_assert(sizeof(InterfaceInfo) == 284 && alignof(InterfaceInfo) == 4);

// Calls use num = 1: the 9.1 connect/listen layouts (224/24 bytes) share the
// same fields through tag/err. Newer providers also read the zero-initialized tail.
struct SocketConnectInfoT {
    void* socketHandle;
    HccpIpAddr remoteIp;
    unsigned int port;
    char tag[192];
    bool tagChkDis;
    unsigned char resv[7];
};

struct SocketListenInfoT {
    void* socketHandle;
    unsigned int port;
    unsigned int phase;
    unsigned int err;
    bool tagChkDis;
    unsigned char resv[7];
};

struct SocketInfoT {
    void* socketHandle;
    void* fdHandle;
    HccpIpAddr remoteIp;
    int status;
    char tag[192];
};

struct SocketCloseInfoT {
    void* socketHandle;
    void* fdHandle;
    int disuseLinger;
};

struct SocketWlistInfoT {
    HccpIpAddr remoteIp;
    unsigned int connLimit;
    char tag[192];
};

static_assert(sizeof(SocketConnectInfoT) == 232 && alignof(SocketConnectInfoT) == 8);
static_assert(offsetof(SocketConnectInfoT, tagChkDis) == 220);
static_assert(offsetof(SocketConnectInfoT, resv) == 221);
static_assert(sizeof(SocketListenInfoT) == 32 && alignof(SocketListenInfoT) == 8);
static_assert(offsetof(SocketListenInfoT, tagChkDis) == 20);
static_assert(offsetof(SocketListenInfoT, resv) == 21);
static_assert(sizeof(SocketInfoT) == 232 && alignof(SocketInfoT) == 8);
static_assert(sizeof(SocketCloseInfoT) == 24 && alignof(SocketCloseInfoT) == 8);
static_assert(sizeof(SocketWlistInfoT) == 212 && alignof(SocketWlistInfoT) == 4);

struct MrInfoT {
    void* addr;
    unsigned long long size;
    int access;
    unsigned int lkey;
    unsigned int rkey;
};

struct QosAttr {
    unsigned char tc;
    unsigned char sl;
    unsigned char reserved[6];
};

struct CqExtAttr {
    int sendCqDepth;
    int recvCqDepth;
    int sendCqCompVector;
    int recvCqCompVector;
};

static_assert(sizeof(MrInfoT) == 32 && alignof(MrInfoT) == 8);
static_assert(sizeof(QosAttr) == 8 && alignof(QosAttr) == 1);
static_assert(sizeof(CqExtAttr) == 16 && alignof(CqExtAttr) == 4);

struct IbvQpCap {
    uint32_t max_send_wr;
    uint32_t max_recv_wr;
    uint32_t max_send_sge;
    uint32_t max_recv_sge;
    uint32_t max_inline_data;
};

struct IbvQpInitAttr {
    void* qp_context;
    void* send_cq;
    void* recv_cq;
    void* srq;
    IbvQpCap cap;
    unsigned int qp_type;
    int sq_sig_all;
};

static_assert(sizeof(IbvQpCap) == 20 && alignof(IbvQpCap) == 4);
static_assert(sizeof(IbvQpInitAttr) == 64 && alignof(IbvQpInitAttr) == 8);
static_assert(offsetof(IbvQpInitAttr, cap) == 32);
static_assert(offsetof(IbvQpInitAttr, qp_type) == 52);

union AiDataPlaneCstmFlag {
    struct {
        uint32_t cqCstm : 1;
        uint32_t reserved : 31;
    } bs;
    uint32_t value;
};

struct QpExtAttrs {
    int qpMode;
    CqExtAttr cqAttr;
    IbvQpInitAttr qpAttr;
    int version;
    int memAlign;
    uint32_t udpSport;
    AiDataPlaneCstmFlag dataPlaneFlag;
    union {
        struct {
            uint32_t useResvMem : 1;
            uint32_t reserved0 : 31;
        } bs;
        uint32_t value;
    } cstmFlag;
    uint32_t resvMemPoolId;
    uint32_t reserved[27];
};

struct AiDataPlaneWq {
    unsigned wqn;
    unsigned long long bufAddr;
    unsigned int wqebbSize;
    unsigned int depth;
    unsigned long long headAddr;
    unsigned long long tailAddr;
    unsigned long long swdbAddr;
    unsigned long long dbReg;
    unsigned int reserved[8];
};

struct AiDataPlaneCq {
    unsigned int cqn;
    unsigned long long bufAddr;
    unsigned int cqeSize;
    unsigned int depth;
    unsigned long long headAddr;
    unsigned long long tailAddr;
    unsigned long long swdbAddr;
    unsigned long long dbReg;
    unsigned int reserved[2];
};

struct AiDataPlaneInfo {
    AiDataPlaneWq sq;
    AiDataPlaneWq rq;
    AiDataPlaneCq scq;
    AiDataPlaneCq rcq;
    unsigned int reserved[8];
};

struct AiQpInfo {
    unsigned long long aiQpAddr;
    unsigned int sqIndex;
    unsigned int dbIndex;
    unsigned long long aiScqAddr;
    unsigned long long aiRcqAddr;
    AiDataPlaneInfo dataPlaneInfo;
};

static_assert(sizeof(AiDataPlaneCstmFlag) == 4 && alignof(AiDataPlaneCstmFlag) == 4);
static_assert(sizeof(QpExtAttrs) == 224 && alignof(QpExtAttrs) == 8);
static_assert(offsetof(QpExtAttrs, qpAttr) == 24);
static_assert(offsetof(QpExtAttrs, version) == 88);
static_assert(offsetof(QpExtAttrs, dataPlaneFlag) == 100);
static_assert(offsetof(QpExtAttrs, cstmFlag) == 104);
static_assert(offsetof(QpExtAttrs, resvMemPoolId) == 108);
static_assert(offsetof(QpExtAttrs, reserved) == 112);
static_assert(sizeof(AiDataPlaneWq) == 88 && alignof(AiDataPlaneWq) == 8);
static_assert(sizeof(AiDataPlaneCq) == 64 && alignof(AiDataPlaneCq) == 8);
static_assert(sizeof(AiDataPlaneInfo) == 336 && alignof(AiDataPlaneInfo) == 8);
static_assert(sizeof(AiQpInfo) == 368 && alignof(AiQpInfo) == 8);
static_assert(offsetof(AiQpInfo, dataPlaneInfo) == 32);

struct SgList {
    uint64_t addr;
    uint32_t len;
    uint32_t lkey;
};

struct WrAuxInfo {
    uint8_t dataType;
    uint8_t reduceType;
    uint32_t notifyOffset;
};

struct WrInfo {
    int sendFlags;
    uint32_t rkey;
    uint32_t op;
    uint32_t immData;
    uint64_t wrId;
    uint64_t dstAddr;
    SgList memList;
    WrAuxInfo aux;
};

struct WqeInfoT {
    unsigned int sqIndex;
    unsigned int wqeIndex;
};

struct DbInfo {
    unsigned int dbIndex;
    unsigned long dbInfo;
};

struct SendWrRsp {
    union {
        WqeInfoT wqeTmp;
        DbInfo db;
    };
};

static_assert(sizeof(SgList) == 16 && alignof(SgList) == 8);
static_assert(sizeof(WrAuxInfo) == 8 && alignof(WrAuxInfo) == 4);
static_assert(sizeof(WrInfo) == 56 && alignof(WrInfo) == 8);
static_assert(offsetof(WrInfo, memList) == 32);
static_assert(offsetof(WrInfo, aux) == 48);
static_assert(sizeof(WqeInfoT) == 8 && alignof(WqeInfoT) == 4);
static_assert(sizeof(DbInfo) == 16 && alignof(DbInfo) == 8);
static_assert(sizeof(SendWrRsp) == 16 && alignof(SendWrRsp) == 8);

struct rdma_lite_wc {
    unsigned long long wr_id;
    unsigned int status;
    unsigned int opcode;
    uint32_t vendor_err;
    uint32_t byte_len;
    uint32_t qp_num;
    uint32_t wc_flags;
};

struct rdma_lite_wc_ext {
    union {
        uint32_t imm_data;
        uint32_t invalidated_rkey;
    };
    uint16_t resv[5];
    uint32_t version;
};

struct rdma_lite_wc_v2 {
    rdma_lite_wc wc;
    rdma_lite_wc_ext ext;
};

static_assert(sizeof(rdma_lite_wc) == 32 && alignof(rdma_lite_wc) == 8);
static_assert(sizeof(rdma_lite_wc_ext) == 20 && alignof(rdma_lite_wc_ext) == 4);
static_assert(sizeof(rdma_lite_wc_v2) == 56 && alignof(rdma_lite_wc_v2) == 8);
static_assert(offsetof(rdma_lite_wc_v2, ext) == 32);

struct ProcExtParam {
    const char* paramInfo;
    uint64_t paramLen;
};

struct NetServiceOpenArgs {
    ProcExtParam* extParamList;
    uint64_t extParamCnt;
};

static_assert(sizeof(ProcExtParam) == 16 && alignof(ProcExtParam) == 8);
static_assert(sizeof(NetServiceOpenArgs) == 16 && alignof(NetServiceOpenArgs) == 8);

using RdmaDbSend = int32_t (*)(uint32_t, uint64_t, void*);

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_HCCP_DEFS_HPP
