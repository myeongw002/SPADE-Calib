FROM crossmodality-calib:jammy-multiscale
USER root
COPY freeze.py /opt/freeze.py
RUN python3 /opt/freeze.py && cmake --build /opt/crossmodality/build -j4 --target iba_global
ENTRYPOINT ["/opt/crossmodality/build/iba_global"]
