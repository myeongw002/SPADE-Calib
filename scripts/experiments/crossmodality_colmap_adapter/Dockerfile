ARG BASE_IMAGE=crossmodality-calib:jammy-restore
FROM ${BASE_IMAGE}
ARG JOBS=4
USER root
COPY colmap_iba_adapter.hpp /opt/crossmodality/include/colmap_iba_adapter.hpp
COPY patch_colmap_iba.py /opt/patch_colmap_iba.py
RUN python3 /opt/patch_colmap_iba.py && \
    cmake --build /opt/crossmodality/build -j"${JOBS}" --target iba_global && \
    ldd /opt/crossmodality/build/iba_global > /tmp/colmap-iba-ldd.txt && \
    ! grep 'not found' /tmp/colmap-iba-ldd.txt && \
    /opt/crossmodality/build/iba_global --help >/dev/null
ENTRYPOINT ["/opt/crossmodality/build/iba_global"]
