#!/bin/bash

# -------- Required Info --------
num_groups=1
if [[ $num_groups -eq 1 ]]; then
  cur_group=0
  my_ip=$(hostname -I | awk '{print $1}')
  ip_addr="$my_ip"
else
  cur_group=$1
  ip_addr=master_ip_address
fi
DATE=$(date +%Y-%m-%d)
# DATE=$(date -d "yesterday" '+%Y-%m-%d')

# === One Results ===
datadir='./dataset'
for g_comm in 16; do
  for seed in 8; do
    for batch_size in 128; do
      l_comm=$(expr $g_comm); avg_size=$l_comm

      # Set hyperparameters based on seed
      if [[ $seed -eq 1 ]]; then
        lr=0.02; m=0.9; epochs=150; minutes=2.5; dataset='cifar'; model='cnn7'; cp=0.9;
      elif [[ $seed -eq 2 ]]; then
        lr=0.2; m=0.9; epochs=150; minutes=6.5; dataset='cifar'; model='resnet20'; cp=0.9;
      elif [[ $seed -eq 3 ]]; then
        lr=0.2; m=0.9; epochs=150; minutes=16.5; dataset='cifar'; model='wrn16x10'; cp=0.1;
      elif [[ $seed -eq 4 ]]; then
        lr=0.2; m=0.9; epochs=150; minutes=6.5; dataset='cifar'; model='vgg16'; cp=0.9;
      elif [[ $seed -eq 5 ]]; then
        lr=0.2; m=0.9; epochs=150; minutes=7.5; dataset='cifar100'; model='resnet34'; cp=0.1;
      elif [[ $seed -eq 6 ]]; then
        lr=0.2; m=0.9; epochs=150; minutes=18.5; dataset='cifar100'; model='wrn28x10'; cp=0.1;
      elif [[ $seed -eq 7 ]]; then
        lr=0.2; m=0.9; epochs=150; minutes=30.5; dataset='cifar100'; model='wrn40x10'; cp=0.1;
      elif [[ $seed -eq 8 ]]; then
        lr=0.2; m=0.9; epochs=100; minutes=1000.5; dataset='ImageNet'; model='resnet50'; cp=0.9;
      fi
      pkill -9 python

      # -- ESAM --
      scaled_minutes=$(awk -v m="$minutes" 'BEGIN {print m * 2.0}')
      for dist_op in 'ESAM'; do
        sp=0.0; mu=0.0; la=0.0; c2=$cp; p2=$cp; division='model'
        check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
        space_mu=$mu; time_mu=$mu; space_la=$la; time_la=$la
        exp_name="$dist_op-$division-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-V12"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)-$model-$dataset"
        python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
          --datadir $datadir --dataset $dataset --model $model --checkpoints_dir $check_dir --minutes $scaled_minutes \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group --exp_name $exp_name \
          --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --division $division \
          --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --train_batch_size 128 --epochs $epochs --use_epochs
        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done

      # -- SAGD --
      # for dist_op in 'SAGD'; do
      #   for mu in 0.1 0.3 0.5; do
      #     sp=0.0; c2=0.1; p2=0.1; la=0.99; division='model'
      #     check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
      #     space_mu=$mu; time_mu=$mu; space_la=$la; time_la=$la
      #     exp_name="$dist_op-$division-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-V12"

      #     echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      #     python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
      #       --datadir $datadir --dataset $dataset --model $model --checkpoints_dir $check_dir --minutes $minutes \
      #       --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group --exp_name $exp_name \
      #       --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --division $division \
      #       --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --train_batch_size 128

      #     echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      #     wait
      #   done
      # done

      # for dist_op in 'SAGD++'; do
      #     for cp in 0.9; do
      #       for sp in 0.0; do
      #       mu=0.0; la=0.0; c2=$cp; p2=$cp; division='model'
      #       check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
      #       space_mu=$mu; time_mu=$mu; space_la=$la; time_la=$la
      #       exp_name="$dist_op-$division-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-V12"

      #       echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      #       python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
      #         --datadir $datadir --dataset $dataset --model $model --checkpoints_dir $check_dir --minutes $minutes \
      #         --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group --exp_name $exp_name \
      #         --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --division $division \
      #         --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --train_batch_size 128

      #       echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      #       wait; sleep 10
      #     done
      #   done
      # done

      # -- BBV/BBV+/BBV++ --
      # for dist_op in 'BBV' 'BBV+' 'BBV++'; do
      #   for sp in 0.0; do
      #     for c2 in 0.9; do
      #       check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
      #       p2=0.1; mu=0.1; la=0.1; division='model'
      #       space_mu=$mu; time_mu=$mu; space_la=$la; time_la=$la
      #       exp_name="$dist_op-$division-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-V12"

      #       echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      #       python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
      #         --datadir $datadir --dataset $dataset --model $model --checkpoints_dir $check_dir --minutes $minutes \
      #         --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group --exp_name $exp_name \
      #         --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --division $division \
      #         --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --train_batch_size 128

      #       echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      #       wait
      #     done
      #   done
      # done

      # --- LSGD/LSGD+ ---
      for dist_op in 'LSGD'; do
        check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
        c1=0.1; c2=0.1; p1=0.1; p2=0.1; avg_size=$l_comm
        exp_name="$dist_op-lr-$lr-l_comm-$l_comm-g_comm-$g_comm-c-$c1-p-$p1-a-$avg_size-m-$m-b-$batch_size-V12"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
          --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
          --batch_size $batch_size --lr $lr --c1 $c1 --c2 $c2 --p1 $p1 --p2 $p2 --mom $m --avg_size $avg_size \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes --epochs $epochs --use_epochs

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done

      # --- EASGD/EASGD+ ---
      for dist_op in 'EASGD'; do
        check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
        c1=0.0; p1=0.0; p2=0.0; c2=0.43
        exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-m-$m-b-$batch_size-V12"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
          --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
          --batch_size $batch_size --lr $lr --c1 $c1 --c2 $c2 --p1 $p1 --p2 $p2 --mom $m \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes --epochs $epochs --use_epochs

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done

      # --- DataParallel SGD ---
      dist_op='DataParallel'
      check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
      exp_name="$dist_op-lr-$lr-m-$m-b-$batch_size-V12"

      echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
        --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
        --batch_size $batch_size --lr $lr --mom $m \
        --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
        --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes --epochs $epochs --use_epochs

      echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      wait

      # --- DataParallel SAM ---
      dist_op='DataParallelSAM'
      check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
      exp_name="$dist_op-lr-$lr-m-$m-b-$batch_size-V12"

      echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
        --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
        --batch_size $batch_size --lr $lr --mom $m \
        --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
        --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes --epochs $epochs --use_epochs

      echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      wait

    done
  done
done
echo "All done..."
exit
