// Copyright 2026 A2O Labs (Apache-2.0).
// P2900 contract macro shim enforcing [BG-R1-1]:
// GCC 15.2.0 -fcontracts defines legacy draft __cpp_contracts == 201906L, so we
// MUST gate C++26 P2900 syntax strictly on (__cpp_contracts >= 202502L).

#pragma once

#if defined(__cpp_contracts) && (__cpp_contracts >= 202502L)
#define ZIPSR_PRE(...) pre(__VA_ARGS__)
#define ZIPSR_POST(...) post(__VA_ARGS__)
#define ZIPSR_CONTRACT_ASSERT(...) contract_assert(__VA_ARGS__)
#define ZIPSR_HAS_P2900_CONTRACTS 1
#else
#define ZIPSR_PRE(...)
#define ZIPSR_POST(...)
#define ZIPSR_CONTRACT_ASSERT(...)
#define ZIPSR_HAS_P2900_CONTRACTS 0
#endif
