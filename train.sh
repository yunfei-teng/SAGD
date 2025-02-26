#!/bin/bash
pkill -9 python

# -------- Required Info --------
num_groups=1
if [[ $num_groups -eq 1 ]]; then
  cur_group=0
  ip_addr='192.168.8.156'
else
  cur_group=$1
  ip_addr='192.168.8.156'
fi
DATE=$(date +%Y-%m-%d)

# === One Results ===
datadir='./dataset'
for g_comm in 16; do
  for seed in 1 2 3 4 5 6 7; do
    for batch_size in 128 256; do
    # for batch_size in 128 256; do
      l_comm=$(expr $g_comm)
      avg_size=$l_comm

      # Set hyperparameters based on seed
      if [[ $seed -eq 1 ]]; then
        lr=0.02; m=0.9; minutes=2.5; dataset='cifar'; model='cnn7'
      elif [[ $seed -eq 2 ]]; then
        lr=0.2; m=0.9; minutes=3.5; dataset='cifar'; model='resnet20'
      elif [[ $seed -eq 3 ]]; then
        lr=0.2; m=0.9; minutes=12.5; dataset='cifar'; model='wrn28x10'
        # lr=0.2; m=0.9; minutes=55.5; dataset='cifar'; model='wrn28x10'
      elif [[ $seed -eq 4 ]]; then
        lr=0.2; m=0.9; minutes=4.5; dataset='cifar100'; model='resnet34'
      elif [[ $seed -eq 5 ]]; then
        lr=0.2; m=0.9; minutes=4.5; dataset='cifar100'; model='vgg16'
        # lr=0.2; m=0.9; minutes=25.5; dataset='cifar100'; model='vgg16'
      elif [[ $seed -eq 6 ]]; then
        lr=0.2; m=0.9; minutes=11.5; dataset='cifar100'; model='wrn28x10'
        # lr=0.2; m=0.9; minutes=55.5; dataset='cifar100'; model='wrn28x10'
      elif [[ $seed -eq 7 ]]; then
        lr=0.2; m=0.9; minutes=20.5; dataset='cifar100'; model='wrn40x10'
      fi

      # -- SAGD --
      for dist_op in 'SAGD'; do
        for c2 in 0.1 0.5; do
          sp=0.0; p2=0.1; mu=0.1; la=0.1; division='model'
          check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
          space_mu=$mu; time_mu=$mu; space_la=$la; time_la=$la
          exp_name="$dist_op-$division-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-V12"

          echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
          python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
            --datadir $datadir --dataset $dataset --model $model --checkpoints_dir $check_dir --minutes $minutes \
            --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group --exp_name $exp_name \
            --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --division $division \
            --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --train_batch_size 128

          echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
          wait
        done
      done

      # -- BBV/BBV+/BBV++ --
      # for dist_op in 'BBV+'; do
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
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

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
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done

      # --- DataParallel ---
      dist_op='DataParallel'
      check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
      exp_name="$dist_op-lr-$lr-m-$m-b-$batch_size-V12"

      echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
        --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
        --batch_size $batch_size --lr $lr --mom $m \
        --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
        --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

      echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      wait

    done
  done
done
echo "All done..."
exit
