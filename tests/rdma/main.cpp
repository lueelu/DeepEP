// Copyright (c) 2026, DeepEP contributors
#include <acl/acl.h>
#include "shmem.h"
#include "sgl_probe.hpp"
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void Check(int status, const char* operation) {
    if (status) throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

// Host TCP coordination only: do not launch an SDK device barrier on a QP
// claimed by the DeepEP queue implementation.
class Control {
    int fd_ = -1;
public:
    Control(int rank, const std::string& ip, int port) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(uint16_t(port));
        if (inet_pton(AF_INET, ip.c_str(), &address.sin_addr) != 1)
            throw std::invalid_argument("Control address must be IPv4");
        if (rank == 0) {
            int server = socket(AF_INET, SOCK_STREAM, 0), yes = 1;
            if (server < 0) throw std::runtime_error("control socket");
            setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
            if (bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) || listen(server, 1)) {
                close(server); throw std::runtime_error("control bind/listen");
            }
            timeval limit{60, 0};
            fd_set ready;
            FD_ZERO(&ready); FD_SET(server, &ready);
            if (select(server+1, &ready, nullptr, nullptr, &limit) <= 0) {
                close(server); throw std::runtime_error("control accept timeout");
            }
            fd_ = accept(server, nullptr, nullptr);
            close(server);
        } else {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            do {
                fd_ = socket(AF_INET, SOCK_STREAM, 0);
                if (fd_ >= 0 && connect(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0) break;
                if (fd_ >= 0) close(fd_);
                fd_ = -1;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            } while (std::chrono::steady_clock::now() < deadline);
        }
        if (fd_ < 0) throw std::runtime_error("control connection");
        timeval limit{120, 0};
        setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
        setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit));
    }
    ~Control() { if (fd_ >= 0) close(fd_); }
    void Barrier(uint8_t generation) {
        uint8_t incoming = 0;
        if (send(fd_, &generation, 1, MSG_NOSIGNAL) != 1 ||
            recv(fd_, &incoming, 1, MSG_WAITALL) != 1 || incoming != generation)
            throw std::runtime_error("control barrier failed");
    }
};
}

int main(int argc, char** argv) {
    using namespace deep_ep::rdma;
    using namespace deep_ep::rdma::probe;
    if (argc < 8 || argc > 10) {
        std::cerr << "Usage: rdma_sgl_probe RANK DEVICE SHMEM_ENDPOINT CONTROL_IP CONTROL_PORT REQUESTS SGID_INDEX [PI_ON_CHIP [SENDER_RANK]]\n";
        return 2;
    }
    try {
        const int rank = std::stoi(argv[1]), device = std::stoi(argv[2]);
        const int port = std::stoi(argv[5]), requests = std::stoi(argv[6]);
        const int sgidIndex = std::stoi(argv[7]);
        const int piOnChip = argc >= 9 ? std::stoi(argv[8]) : DEEPEP_SHMEM_HNS_1825_PI_ON_CHIP;
        const int sender = argc == 10 ? std::stoi(argv[9]) : -1;
        const bool sends = sender == -1 || sender == rank;
        const bool receives = sender == -1 || sender != rank;
        const std::string endpoint = argv[3];
        if ((rank != 0 && rank != 1) || device < 0 || port < 1 || port > 65535 ||
            requests < 6 || requests > 131072 || sgidIndex < 0 || sgidIndex > 127 ||
            sender < -1 || sender > 1 || (piOnChip != 0 && piOnChip != 1) ||
            endpoint.size() >= ACLSHMEM_MAX_IP_PORT_LEN)
            throw std::invalid_argument("Invalid probe arguments");
        Control control(rank, argv[4], port);
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        aclrtStream stream = nullptr;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        aclshmemx_init_attr_t attr{};
        aclshmemx_uniqueid_t uid{};
        attr.my_pe = rank;
        attr.n_pes = 2;
        attr.local_mem_size = 128ULL << 20U;
        std::memcpy(attr.ip_port, endpoint.c_str(), endpoint.size()+1U);
        attr.comm_args = &uid;
        attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_ROCE;
        attr.option_attr.shm_init_timeout = 60;
        attr.option_attr.shm_create_timeout = 60;
        attr.option_attr.control_operation_timeout = 60;
        Check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, 1), "set_qp_num");
        std::cout << "rank=" << rank << " initialize SHMEM (ROCE only, one QP per peer)\n" << std::flush;
        Check(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), "shmem init");
        const uint64_t bytes = kDestination + uint64_t(requests) * kSlotBytes + 512U;
        void* buffer = aclshmem_malloc(bytes);
        if (!buffer) throw std::runtime_error("shmem allocation failed");
        std::vector<uint8_t> data(bytes, 0xa5U);
        for (uint32_t i = 0; i < kDestination; ++i) data[i] = Pattern(rank, i);
        Check(aclrtMemcpy(buffer, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "initialize payload");
        void* storage = nullptr;
        void* result = nullptr;
        Check(aclrtMalloc(&storage, sizeof(Storage), ACL_MEM_MALLOC_HUGE_FIRST), "queue storage");
        Check(aclrtMalloc(&result, 2U*sizeof(ProbeResult), ACL_MEM_MALLOC_HUGE_FIRST), "result storage");
        Check(aclrtMemset(storage, sizeof(Storage), 0, sizeof(Storage)), "zero queue storage");
        Check(aclrtMemset(result, 2U*sizeof(ProbeResult), 0, 2U*sizeof(ProbeResult)), "zero result storage");
        control.Barrier(1);
        const uint32_t half = uint32_t(requests) / 2U;
        ProbeResult results[2]{};
        // Two launches prove that a new kernel can reopen the same persistent
        // queue state after a mixture of single- and multi-BB requests.
        if (sends) {
            deepep_rdma_sgl_probe_launch(stream, buffer, storage, result, 1-rank, 0, half, sgidIndex, piOnChip);
            Check(aclrtSynchronizeStream(stream), "first probe kernel");
            Check(aclrtMemcpy(results, sizeof(ProbeResult), result, sizeof(ProbeResult), ACL_MEMCPY_DEVICE_TO_HOST), "first result");
            if (!results[0].status) {
                deepep_rdma_sgl_probe_launch(stream, buffer, storage, static_cast<uint8_t*>(result)+sizeof(ProbeResult),
                                            1-rank, half, uint32_t(requests)-half, sgidIndex, piOnChip);
                Check(aclrtSynchronizeStream(stream), "second probe kernel");
            }
            Check(aclrtMemcpy(results, sizeof(results), result, sizeof(results), ACL_MEMCPY_DEVICE_TO_HOST), "kernel results");
            for (const auto& r : results) {
                std::cout << "rank=" << rank << " status=" << r.status << " stage=" << r.stage
                    << " request=" << r.request << " syndrome=" << r.syndrome
                    << " SQ=" << r.sqProducer << '/' << r.sqCompleted
                    << " WR=" << r.wrProducer << '/' << r.wrCompleted
                    << " depths=" << r.sqDepth << '/' << r.cqDepth << '\n' << std::flush;
                if (r.status || r.stage != 5U) {
                    std::cerr << "diagnostic[qpn,cqe,localAddr,localBytes,remoteAddr,remoteBytes,buffer,sqDb,sqRec,cqRec,lkey,rkey,cqeOp,cqeSeq,cqeQpn,cqeReady]:";
                    for (auto value : r.diagnostic) std::cerr << ' ' << value;
                    std::cerr << '\n';
                    std::cerr << "first SQ BB (raw dwords, hex):" << std::hex;
                    for (auto word : r.firstWqe) std::cerr << ' ' << word;
                    std::cerr << std::dec << '\n';
                    throw std::runtime_error("probe kernel failed");
                }
            }
        }
        control.Barrier(2); // both senders completed before either receiver is checked
        Check(aclrtMemcpy(data.data(), bytes, buffer, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read remote payload");
        for (uint32_t request = 0; receives && request < uint32_t(requests); ++request) {
            const uint64_t base = kDestination + uint64_t(request) * kSlotBytes;
            uint32_t at = 0;
            for (uint32_t i = 0; i < SgeCount(request); ++i)
                for (uint32_t j = 0; j < SegmentBytes(i); ++j, ++at)
                    if (data[base+at] != Pattern(1-rank, SourceOffset(i)+j))
                        throw std::runtime_error("payload mismatch request=" + std::to_string(request) +
                                                 " byte=" + std::to_string(at));
            for (; at < kSlotBytes; ++at)
                if (data[base+at] != 0xa5U) throw std::runtime_error("destination guard overwritten");
        }
        if (sends && (results[1].wrCompleted != uint32_t(requests) ||
            results[1].sqProducer != results[1].sqCompleted))
            throw std::runtime_error("incomplete queue retirement");
        // Default workload must exercise BOTH physical queue wraps.
        if (sends && uint32_t(requests) >= 8192U &&
            (results[1].sqProducer <= results[1].sqDepth ||
             results[1].wrProducer <= results[1].cqDepth))
            throw std::runtime_error("increase REQUESTS to cover SQ/CQ wrap");
        control.Barrier(3);
        Check(aclrtFree(storage), "free queue storage");
        Check(aclrtFree(result), "free results");
        aclshmem_free(buffer);
        Check(aclshmem_finalize(), "shmem finalize");
        Check(aclrtDestroyStream(stream), "destroy stream");
        Check(aclrtResetDevice(device), "release process device context");
        Check(aclFinalize(), "aclFinalize");
        std::cout << "PASS rank=" << rank << " requests=" << requests
                  << " max_sge=" << kMaxSge << " sender=" << sender
                  << " send_checked=" << sends << " receive_checked=" << receives << '\n';
        return 0;
    } catch (const std::exception& error) {
        // Do not start collective cleanup after asymmetric failure. The
        // bounded two-process launcher must terminate a stranded peer.
        std::cerr << "FAIL: " << error.what() << '\n' << std::flush;
        std::_Exit(1);
    }
}
