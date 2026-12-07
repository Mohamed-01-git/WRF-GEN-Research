#!/bin/sh

workdir="/app"
echo "running geogrid"
year=$1
month=$2
day=$3
ens=$4
mode=$5

cd ${workdir}/datasets/run_${year}_${month}_${day}_${mode}

#find ${workdir}/datasets/my_wrf_simulation \
#  -maxdepth 1 \
#  ! -name '*.txt' \
#  ! -iname '*namelist*' \
#  ! -name 'rsl.*' \
#  ! -name 'slurm.*.out' \
#  ! -name 'wrfbdy_d01' \
#  ! -name '*.log' \
#  -exec ln -s {} \;

#ln -s ~/WRF/* .
#ln -s ~/WPS/* .

echo "clean the residual files"

cd /WPS
rm PL*
rm SFC*
rm met_em*
rm GRIBFILE.*

ln -s ungrib/Variable_Tables/Vtable.ECMWF Vtable

./geogrid.exe

if [[ "$ens" == "ens0" || "$mode" == "pressure" ]]
then
    ./link_grib.csh "${workdir}/datasets/datain_${year}_${month}_${day}/single_${year}_${month}_${day}.grib"
    mkdir -p "${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}"
    echo "link ${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}"
elif [[ "$ens" != "ens00" &&  "$mode" != "pressure" ]]
then
    ./link_grib.csh "${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}/single_${year}_${month}_${day}.grib"
    echo "linking ${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}/single_${year}_${month}_${day}.grib"
fi

cat ml.txt > namelist.wps

echo "ungrib file"

./ungrib.exe

echo "link pressure levels file"

if [[ "$ens" == "ens0" || "$mode" == "surface" ]]
then
./link_grib.csh "${workdir}/datasets/datain_${year}_${month}_${day}/pressure_${year}_${month}_${day}.grib"

elif [[ "$ens" != "ens0" && "$mode" != "surface" ]]

then
./link_grib.csh "${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}/pressure_${year}_${month}_${day}.grib"
fi

cat pl.txt > namelist.wps

echo "ungrib file"

./ungrib.exe

cat met.txt > namelist.wps

echo "metgrid"

./metgrid.exe

#echo "move wps outputs to the directory"
#cp PL:*  /home/mohamed/EHTPIII/PFE/PFE_CODE/heatwave/${sim}/${ens}/wps_out
#cp SFC:*  /home/mohamed/EHTPIII/PFE/PFE_CODE/heatwave/${sim}/${ens}/wps_out
#cp met_em*  /home/mohamed/EHTPIII/PFE/PFE_CODE/heatwave/${sim}/${ens}/wps_out


cd ../WRF/run

rm -f wrfinput* wrfbdy*

rm met_*
rm wrfinput*

ln -sf ../../WPS/met_* .
ls -lh met_em*

./real.exe
ls -lh wrfinput_d01 wrfbdy_d01

mpirun ./wrf.exe 

mkdir -p "${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}/wrf_out"

mv wrfout* "${workdir}/datasets/sim_${year}_${month}_${day}_${mode}/${ens}/wrf_out"
