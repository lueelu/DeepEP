# UBX RoCE ARP 修复

适用于 UBX 双机 EP32 `mte_roce` 在 ACLSHMEM 建链阶段失败、但跨机 RoCE 正常的场景。通用的分层定位思路见 [UBX RoCE / ACLSHMEM 建链失败定位方法](ubx_roce_connection_troubleshooting.md)。

## 1. 现象

启动日志末尾：

```text
RuntimeError: aclshmemx_init_attr failed (status=-4)
```

对应 `/root/shmem/log/aclshmem_<pid>_<timestamp>.log`：

```text
rank[8] channel[153] connect failed, status=2
rank[8] channel connect failed, stop polling, channelNum=527, elapsedMs=15810
connect failed: -4
Transport Manager ConnectWithOptions failed: -4
hybm import entity failed, result: -4
```

`status=-4` 是 `ACLSHMEM_INNER_ERROR`，本身不说明原因；真正的失败是某个 RDMA channel 建链失败。

## 2. 根因

SHMEM 的 `device_rdma` 后端用 **IPv4 GID（GID index 1）** 建链，目的 MAC 由内核邻居表解析。同机不同 RoCE 网口之间的 ARP 没有被正确解析时，QP 无法进入 RTR，channel 建链失败。

典型触发条件：

- 交换机没有对同机不同端口之间的 ARP 做 hairpin（反射中继）或 proxy ARP；
- 本机不会对自己的另一个网口 IP 回 ARP，导致邻居表项为 `FAILED`；
- 跨机 ARP 正常，所以只有同机 rank 之间的 channel 失败。

判别依据：同一对网口用 `ib_write_bw -x 0`（link-local IPv6 GID）能通，用 `-x 1`（IPv4 GID）不通。

> 内核日志里的 `hisdk5 ... RoCE_CMD_ENABLE_HYPER_ROCE_QP ... ret(536870913)` 是干扰项。所有网口都会打印，Hyper RoCE 未配置时驱动会回退，不是本问题的直接原因。

## 3. 定位步骤

### 3.1 确认失败 channel 对应的 peer

EP32 时 `qpNum=17`，`channelNum = 31 × 17 = 527`：

```text
peer_index = channel // 17
qp_index   = channel % 17
```

跳过自己的 rank 后按 rank 升序数 `peer_index`，即可得到远端 rank。

示例：`rank[8] channel[153]` → `peer_index=9` → 远端 rank 10。

### 3.2 确认 rank 对应的 RoCE 网口

在失败 rank 的 plog 中查 `localIp`：

```bash
grep -oE 'localIp\[[0-9.]+\]' /root/ascend/log/run/plog/plog-<pid>_*.log | sort -u
```

或按 `hiroce5 gids` 的 IPv4 列对照。例如：

| rank | IP | RDMA 设备 | netdev |
| ---: | --- | --- | --- |
| 8 | 30.30.30.129 | hrn5_4 | enP1s104f0 |
| 10 | 30.30.30.130 | hrn5_5 | enP1s105f0 |

### 3.3 检查邻居表

```bash
ip neigh show 30.30.30.130
ip neigh show dev enP1s104f0
```

失败组合通常表现为对应接口上的 `FAILED`：

```text
30.30.30.130 dev enP1s104f0 FAILED
30.30.30.129 dev enP1s105f0 FAILED
```

### 3.4 用 perftest 复现

在目的端起 server，在源端起 client：

```bash
# 目的端（例如 .130）
ib_write_bw -d hrn5_5 -x 1 -p 18515 -D 5

# 源端（例如 .129）
ib_write_bw -d hrn5_4 -x 1 -p 18515 -D 5 30.30.30.130
```

失败时 server 端会报：

```text
Failed to modify QP ... to RTR
Unable to Connect the HCA's through the link
```

再用 `-x 0` 对比。若 `-x 0` 通、`-x 1` 不通，即可确认是 IPv4 GID/ARP 问题。

### 3.5 静态 ARP 验证

只给失败的一对加永久邻居表项，再跑一次 perftest：

```bash
ip neigh replace 30.30.30.130 lladdr 66:66:66:f2:0a:14 dev enP1s104f0 nud permanent
ip neigh replace 30.30.30.129 lladdr 66:66:66:f2:0a:13 dev enP1s105f0 nud permanent
```

如果 perftest 立即恢复，即可确认根因。

## 4. 修复

在**两台节点**上分别为 8 个 RoCE 网口写入本机其他 7 个网口 IP 的永久 ARP 条目（每台 56 条）。脚本自动从接口读取 IP 和 MAC，不依赖固定地址。

### 4.1 本机执行

把下面内容保存为 `ubx-roce-arp.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail

ifs=(
  ens100f0 ens101f0 ens102f0 ens103f0
  enP1s104f0 enP1s105f0 enP1s106f0 enP1s107f0
)

declare -A ip_of mac_of
for i in "${ifs[@]}"; do
  ip_of[$i]=$(ip -4 -o addr show dev "$i" | awk '{print $4}' | cut -d/ -f1)
  mac_of[$i]=$(cat "/sys/class/net/$i/address")
done

for i in "${ifs[@]}"; do
  for j in "${ifs[@]}"; do
    [[ $i == "$j" ]] && continue
    ip neigh replace "${ip_of[$j]}" lladdr "${mac_of[$j]}" dev "$i" nud permanent
  done
done

echo "permanent ARP entries: $(ip neigh show | grep -c PERMANENT)"
```

执行：

```bash
chmod +x ubx-roce-arp.sh
sudo ./ubx-roce-arp.sh
```

预期输出：

```text
permanent ARP entries: 56
```

### 4.2 通过 SSH 一次修两台

在 90.90.93.84 上执行：

```bash
for host in 90.90.93.84 90.90.93.188; do
  ssh -o BatchMode=yes "root@$host" 'bash -s' <<'EOF'
set -e
ifs="ens100f0 ens101f0 ens102f0 ens103f0 enP1s104f0 enP1s105f0 enP1s106f0 enP1s107f0"
map=""
for i in $ifs; do
  ip=$(ip -4 -o addr show dev $i | awk '{print $4}' | cut -d/ -f1)
  mac=$(cat /sys/class/net/$i/address)
  map="$map $ip:$mac"
done
for i in $ifs; do
  lip=$(ip -4 -o addr show dev $i | awk '{print $4}' | cut -d/ -f1)
  for pair in $map; do
    oip=${pair%%:*}; omac=${pair#*:}
    [ "$oip" = "$lip" ] && continue
    ip neigh replace "$oip" lladdr "$omac" dev "$i" nud permanent
  done
done
echo "$(hostname): $(ip neigh show | grep -c PERMANENT) permanent entries"
EOF
done
```

### 4.3 验证

```bash
ip neigh show | grep -c PERMANENT   # 两台都应为 56
```

然后重跑之前失败的 perftest 组合，例如：

```bash
# 目的端 .130
ib_write_bw -d hrn5_5 -x 1 -p 18515 -D 5
# 源端 .129
ib_write_bw -d hrn5_4 -x 1 -p 18515 -D 5 30.30.30.130
```

修复后应看到 `BW average`，不再出现 `Failed to modify QP to RTR`。

## 5. 持久化

永久 ARP 条目在重启后丢失。二选一：

### 5.1 systemd oneshot（推荐）

```ini
# /etc/systemd/system/ubx-roce-arp.service
[Unit]
Description=Populate UBX RoCE permanent ARP entries
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/ubx-roce-arp.sh
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

```bash
sudo install -m 755 ubx-roce-arp.sh /usr/local/sbin/ubx-roce-arp.sh
sudo systemctl daemon-reload
sudo systemctl enable --now ubx-roce-arp.service
```

### 5.2 启动脚本中调用

在跑 benchmark 的 shell 中、`torchrun` 之前调用一次 `ubx-roce-arp.sh` 即可。适合临时环境，不改系统配置。

## 6. 长期方案

1. **交换机侧**：对同机多网口之间的 ARP/广播开启 hairpin（反射中继）或 proxy ARP，这是根治办法。
2. **SHMEM 侧**：若后续版本支持选择 GID index，可改用 link-local IPv6 GID（index 0）；本次实测该路径不依赖 IPv4 ARP。
3. **主机侧**：保留上面的 systemd 服务，避免每次重启后手工补 ARP。

## 7. 已验证记录

2026-11-30，节点 `90.90.93.84` / `90.90.93.188`，EP32 `mte_roce`：

- 失败：`rank[8] channel[153]` → rank8(`.129`, `hrn5_4`) → rank10(`.130`, `hrn5_5`)
- `ib_write_bw -x 1`：`.129 → .130` 稳定失败；`-x 0` 成功
- `ip neigh`：`.130 dev enP1s104f0 FAILED`、`.129 dev enP1s105f0 FAILED`
- 加永久 ARP 后：`.129 → .130`、`.129 → .131`、`.129 → .132`、`.128 → .130` 全部通过
- node1 的 `.112 → .114` 等失败组合同样恢复
