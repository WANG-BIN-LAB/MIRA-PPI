# Source this file after activating the mira-ppi environment.
_mira_libs=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia
for _mira_component in nvjitlink cuda_runtime cublas cusparse; do
    _mira_dir="$_mira_libs/$_mira_component/lib"
    if [ -d "$_mira_dir" ]; then
        export LD_LIBRARY_PATH="$_mira_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
unset _mira_libs _mira_component _mira_dir
export DGLBACKEND=pytorch
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
