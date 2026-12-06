#!/bin/sh


root_dir="/app"

for yml in "$root_dir"/namelists/*.yml;do
        bash ./bash_scripts/all.sh $root_dir $yml
done
