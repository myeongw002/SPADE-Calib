ARG BASE_IMAGE=crossmodality-calib:jammy-colmap
FROM ${BASE_IMAGE}
USER root
ARG JOBS=4
COPY patch.py /opt/patch_scales.py
RUN python3 /opt/patch_scales.py && \
    cmake --build /opt/crossmodality/build -j"${JOBS}" --target iba_global && \
    /opt/crossmodality/build/iba_global --help >/dev/null
ENTRYPOINT ["/opt/crossmodality/build/iba_global"]
