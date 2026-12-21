/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_HCCP_DEFS_HPP
#define PTO_COMM_ASYNC_URMA_HCCP_DEFS_HPP

#include <cstddef>
#include <cstdint>

namespace pto::comm::urma::hccp {

// LP64 Host ABI for the HCCP entry points provided by CANN libra.so.
// Layouts follow Hcomm fa155ba71ef0d7e3c64234a2b5862b4bdbf57a99, hccp/inc/network.
// One-byte provider bool fields use uint8_t and retain their 0/1 encoding.
constexpr int NETWORK_OFFLINE = 1;
constexpr int kOthersEagain = 128301;
constexpr uint32_t kEidNameSize = 64U;
constexpr uint32_t kQpKeySize = 64U;
constexpr uint32_t kMemKeySize = 128U;
constexpr uint32_t kPriorityCount = 16U;
constexpr uint32_t TOKEN_POLICY_PLAIN_TEXT = 1U;

// Runtime ABI used only by the shared-JFC control path. Keep these declarations
// internal so ordinary URMA consumers need no Runtime private header paths.
enum UbDevQueryCmd { QUERY_PROCESS_TOKEN = 0, QUERY_TYPE_BUFF = 1 };

struct ProcExtParam {
    const char* paramInfo;
    uint64_t paramLen;
};

struct NetServiceOpenArgs {
    ProcExtParam* extParamList;
    uint64_t extParamCnt;
};

struct MemUbTokenInfo {
    uint64_t va;
    uint64_t size;
    uint32_t tokenId;
    uint32_t tokenValue;
};

static_assert(sizeof(UbDevQueryCmd) == 4);
static_assert(sizeof(ProcExtParam) == 16 && alignof(ProcExtParam) == 8);
static_assert(sizeof(NetServiceOpenArgs) == 16 && alignof(NetServiceOpenArgs) == 8);
static_assert(sizeof(MemUbTokenInfo) == 24 && alignof(MemUbTokenInfo) == 8);

using RtOpenNetServiceFn = int32_t (*)(const NetServiceOpenArgs*);
using RtUbDevQueryInfoFn = int32_t (*)(UbDevQueryCmd, void*);

enum TransportModeT { CONN_RM = 1 };

struct RaInfo {
    int mode;
    unsigned int phyId;
};

struct RaInitConfig {
    unsigned int phyId;
    unsigned int nicPosition;
    int hdcType;
    uint8_t enableHdcAsync;
};

union HccpEid {
    uint8_t raw[16U];
    struct {
        uint64_t reserved;
        uint32_t prefix;
        uint32_t addr;
    } in4;
    struct {
        uint64_t subnetPrefix;
        uint64_t interfaceId;
    } in6;
};

struct HccpDevEidInfo {
    char name[kEidNameSize];
    uint32_t type;
    uint32_t eidIndex;
    HccpEid eid;
    uint32_t dieId;
    uint32_t chipId;
    uint32_t funcId;
    uint32_t devFeature;
};

struct CtxInitCfg {
    int mode;
};

struct CtxInitAttr {
    unsigned int phyId;
    union {
        struct {
            uint32_t eidIndex;
            uint32_t resv0;
            HccpEid eid;
        } ub;
    };
    uint32_t resv[16U];
};

union TpTypeCap {
    struct {
        uint32_t rtp : 1;
        uint32_t ctp : 1;
        uint32_t utp : 1;
        uint32_t reserved : 29;
    } bs;
    uint32_t value;
};

union TpFeature {
    struct {
        uint32_t rmMultiPath : 1;
        uint32_t rcMultiPath : 1;
        uint32_t reserved : 30;
    } bs;
    uint32_t value;
};

union TpTypeEn {
    struct {
        uint32_t rtp : 1;
        uint32_t ctp : 1;
        uint32_t utp : 1;
        uint32_t reserved : 29;
    } bs;
    uint32_t value;
};

struct CtxSlInfo {
    uint32_t SL;
    TpTypeEn tpType;
};

struct DevBaseAttr {
    uint32_t sqMaxDepth;
    uint32_t rqMaxDepth;
    uint32_t sqMaxSge;
    uint32_t rqMaxSge;
    union {
        struct {
            uint32_t maxJfsInlineLen;
            uint32_t maxJfsRsge;
            uint32_t dieId;
            uint32_t chipId;
            uint32_t funcId;
            TpTypeCap rmTpCap;
            TpTypeCap rcTpCap;
            TpTypeCap umTpCap;
            TpFeature tpFeat;
            CtxSlInfo priorityInfo[kPriorityCount];
            uint32_t resv0;
        } ub;
    };
    uint32_t maxReadSize;
    uint32_t maxWriteSize;
    uint64_t maxMsgSize;
    uint32_t resv[12U];
};

struct HccpMemInfo {
    uint64_t addr;
    uint64_t size;
};

struct MemKey {
    uint8_t value[kMemKeySize];
    uint8_t size;
};

enum MemSegAccessFlags {
    MEM_SEG_ACCESS_LOCAL_ONLY = 1,
    MEM_SEG_ACCESS_READ = (1 << 1U),
    MEM_SEG_ACCESS_WRITE = (1 << 2U),
    MEM_SEG_ACCESS_ATOMIC = (1 << 3U),
};

union RegSegFlag {
    struct {
        uint32_t tokenPolicy : 3;
        uint32_t cacheable : 1;
        uint32_t dsva : 1;
        uint32_t access : 6;
        uint32_t nonPin : 1;
        uint32_t userIova : 1;
        uint32_t tokenIdValid : 1;
        uint32_t reserved : 18;
    } bs;
    uint32_t value;
};

struct MemRegAttr {
    HccpMemInfo mem;
    union {
        struct {
            RegSegFlag flags;
            uint32_t tokenValue;
            void* tokenIdHandle;
        } ub;
    };
    uint32_t resv[8U];
};

struct MemRegInfo {
    MemKey key;
    union {
        struct {
            uint32_t tokenId;
            uint64_t targetSegHandle;
        } ub;
    };
    uint32_t resv[8U];
};

struct MrRegInfoT {
    MemRegAttr in;
    MemRegInfo out;
};

struct HccpTokenId {
    uint32_t tokenId;
};

enum JfcMode {
    JFC_MODE_NORMAL = 0,
    JFC_MODE_STARS_POLL = 1,
    JFC_MODE_CCU_POLL = 2,
    JFC_MODE_USER_CTL_NORMAL = 3,
    JFC_MODE_MAX
};

union JfcFlag {
    struct {
        uint32_t lockFree : 1;
        uint32_t jfcInline : 1;
        uint32_t reserved : 30;
    } bs;
    uint32_t value;
};

struct CqCreateAttr {
    void* chanHandle;
    uint32_t depth;
    union {
        struct {
            uint64_t userCtx;
            JfcMode mode;
            uint32_t ceqn;
            JfcFlag flag;
            struct {
                uint8_t valid;
                uint32_t cqeFlag;
            } ccuExCfg;
        } ub;
    };
};

struct CqCreateInfo {
    uint64_t va;
    uint32_t id;
    uint32_t cqeSize;
    uint64_t bufAddr;
    uint64_t swdbAddr;
};

struct CqInfoT {
    CqCreateAttr in;
    CqCreateInfo out;
};

enum JettyMode {
    JETTY_MODE_URMA_NORMAL = 0,
    JETTY_MODE_CACHE_LOCK_DWQE = 1,
    JETTY_MODE_CCU = 2,
    JETTY_MODE_USER_CTL_NORMAL = 3,
    JETTY_MODE_CCU_TA_CACHE = 4,
    JETTY_MODE_MAX
};

union JettyFlag {
    struct {
        uint32_t shareJfr : 1;
        uint32_t reserved : 31;
    } bs;
    uint32_t value;
};

union JfsFlag {
    struct {
        uint32_t lockFree : 1;
        uint32_t errorSuspend : 1;
        uint32_t outorderComp : 1;
        uint32_t orderType : 8;
        uint32_t multiPath : 1;
        uint32_t reserved : 20;
    } bs;
    uint32_t value;
};

struct JettyQueCfgEx {
    uint32_t buffSize;
    uint64_t buffVa;
};

union CstmJfsFlag {
    struct {
        uint32_t sqCstm : 1;
        uint32_t dbCstm : 1;
        uint32_t dbCtlCstm : 1;
        uint32_t reserved : 29;
    } bs;
    uint32_t value;
};

struct QpCreateAttr {
    void* scqHandle;
    void* rcqHandle;
    void* srqHandle;
    uint32_t sqDepth;
    uint32_t rqDepth;
    TransportModeT transportMode;
    union {
        struct {
            JettyMode mode;
            uint32_t jettyId;
            JettyFlag flag;
            JfsFlag jfsFlag;
            void* tokenIdHandle;
            uint32_t tokenValue;
            uint8_t priority;
            uint8_t rnrRetry;
            uint8_t errTimeout;
            union {
                struct {
                    JettyQueCfgEx sq;
                    uint8_t piType;
                    CstmJfsFlag cstmFlag;
                    uint32_t sqebbNum;
                } extMode;
                struct {
                    uint8_t lockFlag;
                    uint32_t sqeBufIdx;
                } taCacheMode;
            };
        } ub;
    };
    uint32_t resv[16U];
};

struct QpKey {
    uint8_t value[kQpKeySize];
    uint8_t size;
};

struct QpCreateInfo {
    QpKey key;
    union {
        struct {
            uint32_t uasid;
            uint32_t id;
            uint64_t sqBuffVa;
            uint64_t wqebbSize;
            uint64_t dbAddr;
            uint32_t dbTokenId;
            uint32_t shareInfoLen;
            uint64_t shareInfoAddr;
        } ub;
    };
    uint64_t va;
    uint32_t resv[16U];
};

enum JettyGrpPolicy { JETTY_GRP_POLICY_RR = 0, JETTY_GRP_POLICY_HASH_HINT = 1, JETTY_GRP_POLICY_MAX };

enum TargetType { TARGET_TYPE_JFR = 0, TARGET_TYPE_JETTY = 1, TARGET_TYPE_JETTY_GROUP = 2, TARGET_TYPE_MAX };

union ImportJettyFlag {
    struct {
        uint32_t tokenPolicy : 3;
        uint32_t orderType : 8;
        uint32_t shareTp : 1;
        uint32_t reserved : 20;
    } bs;
    uint32_t value;
};

enum JettyImportMode { JETTY_IMPORT_MODE_NORMAL = 0, JETTY_IMPORT_MODE_EXP = 1, JETTY_IMPORT_MODE_MAX };

struct JettyImportExpCfg {
    uint64_t tpHandle;
    uint64_t peerTpHandle;
    uint64_t tag;
    uint32_t txPsn;
    uint32_t rxPsn;
    uint32_t rsv[16U];
};

struct QpImportAttr {
    QpKey key;
    union {
        struct {
            JettyImportMode mode;
            uint32_t tokenValue;
            JettyGrpPolicy policy;
            TargetType type;
            ImportJettyFlag flag;
            JettyImportExpCfg expImportCfg;
            uint32_t tpType;
        } ub;
    };
    uint32_t resv[7U];
};

struct QpImportInfo {
    union {
        struct {
            uint64_t tjettyHandle;
            uint32_t tpn;
        } ub;
    };
    uint32_t resv[8U];
};

struct QpImportInfoT {
    QpImportAttr in;
    QpImportInfo out;
};

union GetTpCfgFlag {
    struct {
        uint32_t ctp : 1;
        uint32_t rtp : 1;
        uint32_t utp : 1;
        uint32_t uboe : 1;
        uint32_t preDefined : 1;
        uint32_t dynamicDefined : 1;
        uint32_t udp : 5;
        uint32_t groupId : 15;
        uint32_t reserved : 6;
    } bs;
    uint32_t value;
};

struct GetTpCfg {
    GetTpCfgFlag flag;
    TransportModeT transMode;
    HccpEid localEid;
    HccpEid peerEid;
};

struct HccpTpInfo {
    uint64_t tpHandle;
    uint32_t resv;
};

struct AsyncReqResult {
    int reqResult;
    unsigned int interfaceOpcode;
};

static_assert(sizeof(void*) == 8);
static_assert(sizeof(int) == 4 && sizeof(unsigned int) == 4);
static_assert(sizeof(TransportModeT) == 4 && alignof(TransportModeT) == 4);
static_assert(sizeof(RaInfo) == 8 && alignof(RaInfo) == 4);
static_assert(sizeof(RaInitConfig) == 16 && alignof(RaInitConfig) == 4);
static_assert(offsetof(RaInitConfig, enableHdcAsync) == 12);
static_assert(sizeof(HccpEid) == 16 && alignof(HccpEid) == 8);
static_assert(sizeof(HccpDevEidInfo) == 104 && alignof(HccpDevEidInfo) == 8);
static_assert(offsetof(HccpDevEidInfo, eid) == 72);
static_assert(sizeof(CtxInitCfg) == 4 && alignof(CtxInitCfg) == 4);
static_assert(sizeof(CtxInitAttr) == 96 && alignof(CtxInitAttr) == 8);
static_assert(offsetof(CtxInitAttr, ub) == 8);
static_assert(offsetof(CtxInitAttr, resv) == 32);
static_assert(sizeof(TpTypeCap) == 4 && alignof(TpTypeCap) == 4);
static_assert(sizeof(TpFeature) == 4 && alignof(TpFeature) == 4);
static_assert(sizeof(TpTypeEn) == 4 && alignof(TpTypeEn) == 4);
static_assert(sizeof(CtxSlInfo) == 8 && alignof(CtxSlInfo) == 4);
static_assert(sizeof(DevBaseAttr) == 248 && alignof(DevBaseAttr) == 8);
static_assert(offsetof(DevBaseAttr, maxReadSize) == 184);
static_assert(offsetof(DevBaseAttr, maxWriteSize) == 188);
static_assert(offsetof(DevBaseAttr, maxMsgSize) == 192);
static_assert(sizeof(HccpMemInfo) == 16 && alignof(HccpMemInfo) == 8);
static_assert(sizeof(MemKey) == 129 && alignof(MemKey) == 1);
static_assert(offsetof(MemKey, size) == 128);
static_assert(sizeof(RegSegFlag) == 4 && alignof(RegSegFlag) == 4);
static_assert(sizeof(MemRegAttr) == 64 && alignof(MemRegAttr) == 8);
static_assert(offsetof(MemRegAttr, ub) == 16);
static_assert(sizeof(MemRegInfo) == 184 && alignof(MemRegInfo) == 8);
static_assert(offsetof(MemRegInfo, ub) == 136);
static_assert(sizeof(MrRegInfoT) == 248 && alignof(MrRegInfoT) == 8);
static_assert(offsetof(MrRegInfoT, out) == 64);
static_assert(sizeof(HccpTokenId) == 4 && alignof(HccpTokenId) == 4);
static_assert(sizeof(JfcMode) == 4 && alignof(JfcMode) == 4);
static_assert(sizeof(JfcFlag) == 4 && alignof(JfcFlag) == 4);
static_assert(sizeof(CqCreateAttr) == 48 && alignof(CqCreateAttr) == 8);
static_assert(offsetof(CqCreateAttr, ub) == 16);
static_assert(sizeof(CqCreateInfo) == 32 && alignof(CqCreateInfo) == 8);
static_assert(sizeof(CqInfoT) == 80 && alignof(CqInfoT) == 8);
static_assert(offsetof(CqInfoT, out) == 48);
static_assert(sizeof(JettyMode) == 4 && alignof(JettyMode) == 4);
static_assert(sizeof(JettyFlag) == 4 && alignof(JettyFlag) == 4);
static_assert(sizeof(JfsFlag) == 4 && alignof(JfsFlag) == 4);
static_assert(sizeof(JettyQueCfgEx) == 16 && alignof(JettyQueCfgEx) == 8);
static_assert(offsetof(JettyQueCfgEx, buffVa) == 8);
static_assert(sizeof(CstmJfsFlag) == 4 && alignof(CstmJfsFlag) == 4);
static_assert(sizeof(QpCreateAttr) == 168 && alignof(QpCreateAttr) == 8);
static_assert(offsetof(QpCreateAttr, ub) == 40);
static_assert(offsetof(QpCreateAttr, resv) == 104);
static_assert(sizeof(QpKey) == 65 && alignof(QpKey) == 1);
static_assert(offsetof(QpKey, size) == 64);
static_assert(sizeof(QpCreateInfo) == 192 && alignof(QpCreateInfo) == 8);
static_assert(offsetof(QpCreateInfo, ub) == 72);
static_assert(offsetof(QpCreateInfo, va) == 120);
static_assert(sizeof(JettyGrpPolicy) == 4 && alignof(JettyGrpPolicy) == 4);
static_assert(sizeof(TargetType) == 4 && alignof(TargetType) == 4);
static_assert(sizeof(ImportJettyFlag) == 4 && alignof(ImportJettyFlag) == 4);
static_assert(sizeof(JettyImportMode) == 4 && alignof(JettyImportMode) == 4);
static_assert(sizeof(JettyImportExpCfg) == 96 && alignof(JettyImportExpCfg) == 8);
static_assert(sizeof(QpImportAttr) == 232 && alignof(QpImportAttr) == 8);
static_assert(offsetof(QpImportAttr, ub) == 72);
static_assert(offsetof(QpImportAttr, resv) == 200);
static_assert(sizeof(QpImportInfo) == 48 && alignof(QpImportInfo) == 8);
static_assert(offsetof(QpImportInfo, resv) == 16);
static_assert(sizeof(QpImportInfoT) == 280 && alignof(QpImportInfoT) == 8);
static_assert(offsetof(QpImportInfoT, out) == 232);
static_assert(sizeof(GetTpCfgFlag) == 4 && alignof(GetTpCfgFlag) == 4);
static_assert(sizeof(GetTpCfg) == 40 && alignof(GetTpCfg) == 8);
static_assert(offsetof(GetTpCfg, localEid) == 8);
static_assert(sizeof(HccpTpInfo) == 16 && alignof(HccpTpInfo) == 8);
static_assert(sizeof(AsyncReqResult) == 8 && alignof(AsyncReqResult) == 4);

using RaInitFn = int (*)(RaInitConfig*);
using RaGetDevEidInfoNumFn = int (*)(RaInfo, unsigned int*);
using RaGetDevEidInfoListFn = int (*)(RaInfo, HccpDevEidInfo*, unsigned int*);
using RaCtxInitFn = int (*)(CtxInitCfg*, CtxInitAttr*, void**);
using RaGetDevBaseAttrFn = int (*)(void*, DevBaseAttr*);
using RaCtxTokenIdAllocFn = int (*)(void*, HccpTokenId*, void**);
using RaCtxLmemRegisterFn = int (*)(void*, MrRegInfoT*, void**);
using RaCtxLmemUnregisterFn = int (*)(void*, void*);
using RaCtxCqCreateFn = int (*)(void*, CqInfoT*, void**);
using RaCtxQpCreateFn = int (*)(void*, QpCreateAttr*, QpCreateInfo*, void**);
using RaGetTpInfoListAsyncFn = int (*)(void*, GetTpCfg*, HccpTpInfo*, unsigned int*, void**);
using RaGetAsyncReqResultFn = int (*)(void*, AsyncReqResult*);
using RaCtxQpImportFn = int (*)(void*, QpImportInfoT*, void**);
using RaCtxQpUnimportFn = int (*)(void*, void*);
using RaCtxQpDestroyFn = int (*)(void*);
using RaCtxCqDestroyFn = int (*)(void*, void*);
using RaCtxTokenIdFreeFn = int (*)(void*, void*);
using RaCtxDeinitFn = int (*)(void*);

} // namespace pto::comm::urma::hccp

#endif // PTO_COMM_ASYNC_URMA_HCCP_DEFS_HPP
