{
  lib,
  pkgs,
  stdenvNoCC,
  fetchFromGitHub,
  python3,
  systemd,
  util-linux,
  autoAddDriverRunpath,
  unit2nix ? null,
}:

let
  system = pkgs.stdenv.hostPlatform.system;
  unit2nixSrc =
    if unit2nix != null then
      unit2nix
    else
      fetchFromGitHub {
        owner = "brittonr";
        repo = "unit2nix";
        rev = "bf5ab90a9e596247e42c4ef32aefc94b80ff095e";
        hash = "sha256-AemkLai6pRFP/jpVCQGyjCGREuzwV3a5oWbVcY4V0S4=";
      };
  buildFromUnitGraph =
    if unit2nix != null then
      unit2nix.lib.${system}.buildFromUnitGraph
    else
      import "${unit2nixSrc}/lib/build-from-unit-graph.nix";
  buildFromUnitGraphAuto =
    if unit2nix != null then
      unit2nix.lib.${system}.buildFromUnitGraphAuto
    else
      import "${unit2nixSrc}/lib/auto.nix";

  prodSrc = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./crates
      ./src
      ./examples
    ];
  };

  src = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./crates
      ./src
      ./tests
      ./examples
    ];
  };

  mkWs = wsSrc: extraCrateOverrides:
    let
      wsArgs = {
        inherit pkgs extraCrateOverrides;
        src = wsSrc;
      };
    in
    if system == "x86_64-linux" then
      buildFromUnitGraph (wsArgs // { resolvedJson = ./build-plan.json; })
    else
      buildFromUnitGraphAuto (wsArgs // { src = src; includeDev = true; });

  ws = mkWs prodSrc {
    gpu-arbiter = _attrs: {
      # CLI package builds the rlib + 9 binaries; Python cdylib is built in python-package.nix.
      type = [ "rlib" ];
      codegenUnits = 16;
      COMPILER_SYSTEMCTL = "${systemd}/bin/systemctl";
    };
  };

  gpuArbiter = ws.workspaceMembers."gpu-arbiter".build;
  nvmlMock = ws.workspaceMembers."nvml-mock".build;

  # Dedicated test workspace reusing all cached registry crates AND the already-built
  # production CLI binaries (`CARGO_BIN_EXE_*`) so tests never recompile all 9 CLIs.
  testWs = mkWs src {
    gpu-arbiter = attrs: {
      type = [ "rlib" ];
      crateBin = [ ];
      codegenUnits = 16;
      COMPILER_SYSTEMCTL = "${systemd}/bin/systemctl";
      preBuild = (attrs.preBuild or "") + ''
        if [ -n "''${buildTests:-}" ]; then
          for b in ${gpuArbiter}/bin/*; do
            [ -x "$b" ] || continue
            name=$(basename "$b")
            CARGO_BIN_EXE_ENV+=("CARGO_BIN_EXE_$name=$b")
          done
        fi
      '';
      # In buildTests mode, buildRustCrate compiles all tests/*.rs with `--test`.
      # Recompile the two `harness = false` integration tests as plain binaries so their `fn main()` runs.
      postBuild = (attrs.postBuild or "") + ''
        if [ -n "''${buildTests:-}" ]; then
          build_bin descriptor_limit tests/descriptor_limit.rs
          build_bin peer_identity tests/peer_identity.rs
        fi
      '';
    };
  };

  gpuArbiterTestBins = (testWs.test.workspaceMembers."gpu-arbiter".build).override {
    buildTests = true;
  };
  gpuArbiterCheck = pkgs.runCommand "test-gpu-arbiter" {
    # setsid: a party test starts a nested session in a shell.
    nativeBuildInputs = [ python3 util-linux ];
  } ''
    export CARGO_MANIFEST_DIR=${lib.escapeShellArg "${src}"}
    export RUST_TEST_THREADS=4
    export GPU_QUEUE_TEST_NVML="${nvmlMock.lib}/lib/libnvml_mock.so"
    export GPU_QUEUE_TEST_BIN_DIR="${gpuArbiter}/bin"
    export GPU_QUEUE_TEST_LOG_DIR="$TMPDIR/daemon-logs"
    cd -- "$CARGO_MANIFEST_DIR"
    ran_test=0
    for t in "${gpuArbiterTestBins}"/tests/*; do
      if [ -f "$t" ] && [ -x "$t" ]; then
        printf 'Running test: %s\n' "$(basename -- "$t")"
        "$t" || exit $?
        ran_test=1
      fi
    done
    if [ "$ran_test" = 0 ]; then
      echo 'unit2nix: no executable test binaries found for gpu-arbiter' >&2
      exit 1
    fi
    ${python3.interpreter} tests/compiler_actor.py
    touch "$out"
  '';

  test = testWs.test // {
    check = testWs.test.check // {
      gpu-arbiter = gpuArbiterCheck;
    };
  };
in
stdenvNoCC.mkDerivation {
  pname = "gpu-queue";
  version = "0.1.0";
  dontUnpack = true;
  dontBuild = true;
  # A daemon given NVML by name (`libnvidia-ml.so.1`) finds the host driver's library on NixOS.
  # Must run on the final derivation after fixupPhase's shrink-rpath.
  nativeBuildInputs = [ autoAddDriverRunpath ];

  installPhase = ''
    runHook preInstall
    mkdir -p $out/bin
    cp -a ${gpuArbiter}/bin/* $out/bin/
    ln -s nix-build-tracker $out/bin/nix-pre-build-hook
    # The mock NVML library the Python package's tests hand their daemons.
    install -Dm755 "${nvmlMock.lib}/lib/libnvml_mock.so" $out/libexec/gpu-queue/libnvml_mock.so
    mkdir -p $out/share/systemd/user
    cat > $out/share/systemd/user/doggy-compile.service <<EOF
    [Unit]
    Description=Rust compiler queue
    RefuseManualStop=yes
    StartLimitIntervalSec=0
    [Service]
    Type=notify
    NotifyAccess=main
    ExecStart=$out/bin/compile-queue
    Restart=always
    RestartSec=2
    RestartSteps=5
    RestartMaxDelaySec=30
    WatchdogSec=60
    TimeoutStartSec=120
    TimeoutStopSec=infinity
    KillMode=process
    KillSignal=SIGTERM
    UMask=0077
    [Install]
    WantedBy=default.target
    EOF
    mkdir -p $out/share/bash-completion/completions
    $out/bin/gpu-run completions bash > $out/share/bash-completion/completions/gpu-run
    runHook postInstall
  '';

  passthru = {
    inherit ws testWs gpuArbiter nvmlMock test;
    clippy = ws.clippy;
  };

  meta = {
    description = "Shares one GPU between ninfer-serve and queued jobs, behind a holding proxy";
    platforms = lib.platforms.linux;
    mainProgram = "gpu-queue";
  };
}
