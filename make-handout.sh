#!/bin/bash

# if file exists, remove
if [ -f kdt-handout.tar.gz ]; then
    rm kdt-handout.tar.gz
fi
tar --exclude='__pycache__' --exclude='kdt.egg-info' -czvf \
    kdt-handout.tar.gz \
    kdt-compiler \
    statement.md \
    judger