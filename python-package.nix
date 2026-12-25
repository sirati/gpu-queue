{
  lib,
  pkgs,
  buildPythonPackage,
  fetchFromGitHub,
  gpu-queue,
  python,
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

  rustSrc = lib.fileset.toSource {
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
      ./examples
      ./pyproject.toml
      ./python
      ./tests
    ];
  };

  pyo3Override = _attrs: {
    nativeBuildInputs = [ python ];
    PYO3_PYTHON = "${python}/bin/python3";
  };

  pyWsArgs = {
    inherit pkgs;
    src = rustSrc;
    extraCrateOverrides = {
      pyo3-build-config = pyo3Override;
      # buildRustCrate derives DEP_<CRATE>_* from crateName instead of Cargo's `links` field;
      # pyo3 0.30 expects DEP_PYTHON_* (links = "python") and DEP_PYO3_PYTHON_* (links = "pyo3-python").
      pyo3-ffi = _attrs: {
        nativeBuildInputs = [ python ];
        PYO3_PYTHON = "${python}/bin/python3";
        postConfigure = ''
          if [ -s target/env ]; then
            sed 's/^export DEP_PYO3_FFI_/export DEP_PYTHON_/' target/env > target/env.links
            cat target/env.links >> target/env
            rm -f target/env.links
          fi
        '';
      };
      pyo3 = _attrs: {
        nativeBuildInputs = [ python ];
        PYO3_PYTHON = "${python}/bin/python3";
        postConfigure = ''
          if [ -s target/env ]; then
            sed 's/^export DEP_PYO3_/export DEP_PYO3_PYTHON_/' target/env > target/env.links
            cat target/env.links >> target/env
            rm -f target/env.links
          fi
        '';
      };
      gpu-arbiter = attrs: {
        nativeBuildInputs = (attrs.nativeBuildInputs or [ ]) ++ [ python ];
        PYO3_PYTHON = "${python}/bin/python3";
        # Read by rustc (option_env!), pointing native Python leases to the installed binaries.
        GPU_QUEUE_BIN = "${gpu-queue}/bin";
        COMPILER_SYSTEMCTL = "${pkgs.systemd}/bin/systemctl";
        # Build only the PyO3 cdylib extension; all 9 CLI binaries come from `gpu-queue`.
        crateBin = [ ];
        type = [ "cdylib" ];
        codegenUnits = 16;
      };
    };
  };

  pyWs =
    if system == "x86_64-linux" then
      buildFromUnitGraph (pyWsArgs // { resolvedJson = ./build-plan-python.json; })
    else
      buildFromUnitGraphAuto (pyWsArgs // { inherit src; features = [ "python" ]; });

  pyArbiter = pyWs.workspaceMembers."gpu-arbiter".build;
in
buildPythonPackage {
  pname = "gpu-queue";
  version = "0.1.0";
  format = "other";
  inherit src;

  dontBuild = true;
  installPhase = ''
    runHook preInstall
    site="$out/${python.sitePackages}"
    mkdir -p "$site/gpu_queue" "$site/gpu_queue-0.1.0.dist-info"
    cp -r python/gpu_queue/. "$site/gpu_queue/"
    install -Dm755 "${pyArbiter.lib}/lib/libgpu_arbiter.so" "$site/gpu_queue/_native.so"
    cat > "$site/gpu_queue-0.1.0.dist-info/METADATA" <<EOF
    Metadata-Version: 2.1
    Name: gpu-queue
    Version: 0.1.0
    EOF
    runHook postInstall
  '';

  doCheck = true;
  checkPhase = ''
    runHook preCheck
    export GPU_QUEUE_TEST_BIN_DIR=${gpu-queue}/bin
    export GPU_QUEUE_TEST_PACKAGE_BIN=${gpu-queue}/bin
    export GPU_QUEUE_TEST_NVML=${gpu-queue}/libexec/gpu-queue/libnvml_mock.so
    export GPU_QUEUE_TEST_EXTENSION=$(find "$out" -name '_native*.so' -print -quit)
    ${python.interpreter} -m unittest discover -s tests -p test_python_shutdown.py -v
    ${python.interpreter} -m unittest discover -s tests -p test_python_compiler.py -v
    ${python.interpreter} -m unittest discover -s tests -p test_python_restart.py -v
    runHook postCheck
  '';
  pythonImportsCheck = [ "gpu_queue" ];

  passthru = {
    inherit pyWs pyArbiter;
  };

  meta.platforms = lib.platforms.linux;
}
