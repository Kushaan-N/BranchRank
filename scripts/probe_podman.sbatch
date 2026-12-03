#!/bin/bash
# Read-only probe: can Harbor's agent runs (Docker / rootless podman) work on a Unity compute node?
# Installs nothing, starts no long-lived service.   sbatch scripts/probe_podman.sbatch
#SBATCH --job-name=wmx-probe-podman
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
echo "== host"; hostname; date; cat /etc/os-release | head -2
echo "== binaries"; for b in podman docker docker-compose podman-compose nvidia-ctk newuidmap newgidmap uv harbor slirp4netns pasta fuse-overlayfs; do printf '%-16s %s\n' "$b" "$(command -v $b || echo -)"; done
echo "== modules"; module -t avail 2>&1 | grep -iE "podman|docker|uv|nvidia-container" || echo "(none matching)"
echo "== subuid/subgid"; grep "^$USER:" /etc/subuid /etc/subgid 2>/dev/null || echo "no subuid/subgid entry for $USER"
echo "== cgroup"; stat -fc %T /sys/fs/cgroup; cat /proc/self/cgroup
cg=/sys/fs/cgroup$(awk -F: '/^0::/{print $3}' /proc/self/cgroup)
echo "own cgroup: $cg"; echo "controllers: $(cat $cg/cgroup.controllers 2>/dev/null || echo '?')"
echo "subtree_control: $(cat $cg/cgroup.subtree_control 2>/dev/null || echo '?')"
echo "writable: $([ -w "$cg" ] && echo yes || echo no)"
echo "== user namespaces"; cat /proc/sys/user/max_user_namespaces 2>/dev/null; unshare -Ur true 2>&1 && echo "unshare -Ur: ok"
echo "== XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-unset}"
if command -v podman >/dev/null; then
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$TMPDIR/xdg}"; mkdir -p "$XDG_RUNTIME_DIR"
  echo "== podman info"; timeout 120 podman info --format '{{.Host.CgroupsVersion}} {{.Host.CgroupManager}} {{.Store.GraphDriverName}} {{.Host.Security.Rootless}}' 2>&1 | tail -5
  echo "== podman run (cpu limit, the thing Harbor needs)"; timeout 300 podman run --rm --cpus=1 docker.io/library/alpine:3.19 echo container-ok 2>&1 | tail -5
fi
date
