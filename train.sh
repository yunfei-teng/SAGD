#!/bin/bash

# -------- Required Info --------
num_groups=1
if [[ $num_groups -eq 1 ]]; then
  cur_group=0
  ip_addr='172.24.209.137'
else
  cur_group=$1
  ip_addr='172.24.209.137'
fi

DATE=$(date +%Y-%m-%d)
pkill -9 python

# === One Results ===
datadir='./dataset'
for g_comm in 16; do
  for seed in 1 2 3 4 5 6 7; do
    for batch_size in 128 256 512; do
      l_comm=$(expr $g_comm)
      avg_size=$l_comm

      # Set hyperparameters based on seed
      if [[ $seed -eq 1 ]]; then
        lr=0.01; m=0.9; minutes=8.5; dataset='cifar'; model='cnn7'
      elif [[ $seed -eq 2 ]]; then
        lr=0.2; m=0.9; minutes=9.5; dataset='cifar'; model='resnet20'
      elif [[ $seed -eq 3 ]]; then
        lr=0.2; m=0.9; minutes=35.5; dataset='cifar'; model='wrn28x10'
        # lr=0.2; m=0.9; minutes=55.5; dataset='cifar'; model='wrn28x10'
      elif [[ $seed -eq 4 ]]; then
        lr=0.2; m=0.9; minutes=13.5; dataset='cifar100'; model='resnet34'
      elif [[ $seed -eq 5 ]]; then
        lr=0.2; m=0.9; minutes=13.5; dataset='cifar100'; model='vgg16'
        # lr=0.2; m=0.9; minutes=25.5; dataset='cifar100'; model='vgg16'
      elif [[ $seed -eq 6 ]]; then
        lr=0.2; m=0.9; minutes=35.5; dataset='cifar100'; model='wrn28x10'
        # lr=0.2; m=0.9; minutes=55.5; dataset='cifar100'; model='wrn28x10'
      elif [[ $seed -eq 7 ]]; then
        lr=0.2; m=0.9; minutes=65.5; dataset='cifar100'; model='wrn40x10'
      fi

      # -- BBV/BBV+/BBV++ --
      for dist_op in 'BBV' 'BBV+' 'BBV++'; do
        for c2 in 0.1 0.5; do
          check_dir="one_results/$dataset-$model-w$num_groups-$cur_group-$DATE"
          p2=0.1; sp=0.1; mu=0.1; la=0.1; division='model'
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

      # --- LSGD/LSGD+ ---
      for dist_op in 'LSGD' 'LSGD+'; do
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
      for dist_op in 'EASGD' 'EASGD+'; do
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

# === ResNet34: Individual ===
m=0.9; minutes=20
dataset='cifar100'; model='resnet34'; datadir='./dataset'
for lr in 0.2; do
  for g_comm in 16; do
    for seed in 1 2 3 4; do
      l_comm=$(expr $g_comm)
      # -- ResNet34: HSGD --
      dist_op='HSGD'
      for division in 'model'; do
        check_dir="temp_results/HSGD-V12.2-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        c2=0.1; p2=0.1; sp=0.1; batch_size=256
        mu=0.1; space_mu=$mu; time_mu=$mu
        la=0.1; space_la=$la; time_la=$la

        exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-$division"
        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
          --datadir $datadir --dataset $dataset --model $model \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes \
          --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp \
          --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --division $division

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait

        exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-$division-indv"
        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
          --datadir $datadir --dataset $dataset --model $model \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes \
          --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --indiv_update \
          --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --division $division

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait

        exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-$division-rein"
        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
          --datadir $datadir --dataset $dataset --model $model \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes \
          --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp --indiv_update --comm_reinit \
          --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_tm --division $division

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done
    done
  done
done
echo "All done..."
exit

# === ResNet34: AutoMoM ===
m=0.9; minutes=20
dataset='cifar100'; model='resnet34'; datadir='./dataset'
for lr in 0.2; do
  for g_comm in 16; do
    for seed in 1 2 3 4; do
      l_comm=$(expr $g_comm)
      # -- ResNet34: HSGD --
      dist_op='HSGD'
      for division in 'model'; do
        check_dir="temp_results/HSGD-V12-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        c2=0.1; p2=0.1; sp=0.1; batch_size=256
        mu=0.1; space_mu=$mu; time_mu=$mu
        la=0.1; space_la=$la; time_la=$la
        exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-$division"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
          --datadir $datadir --dataset $dataset --model $model \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes \
          --batch_size $batch_size --lr $lr --mom $m --p2 $p2 --c2 $c2 --sp $sp \
          --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_mu --division $division

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done
    done
  done
done

# === ResNet34 ===
m=0.9; minutes=20
dataset='cifar100'; model='resnet34'; datadir='./dataset'
for lr in 0.2; do
  for g_comm in 16; do
    for seed in 1 2 3 4; do
      l_comm=$(expr $g_comm)
      # -- ResNet34: HSGD --
      dist_op='HSGD'
      for division in 'model' 'children'; do
        check_dir="temp_results/HSGD-V11.9.2-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        beta=1.0; c2=0.1; p2=0.1; sp=0.1; batch_size=256
        mu=0.1; space_mu=$mu; time_mu=$mu
        la=0.1; space_la=$la; time_la=$la
        exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-mu-$mu-la-$la-sp-$sp-m-$m-b-$batch_size-$division"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --dist_optimizer $dist_op --l_comm $l_comm --g_comm $g_comm \
          --datadir $datadir --dataset $dataset --model $model \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes \
          --batch_size $batch_size --lr $lr --mom $m --beta $beta --p2 $p2 --c2 $c2 --sp $sp \
          --space_la $space_la --time_la $time_la --space_mu $space_mu --time_mu $time_tm --division $division

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done

      # -- ResNet34: EASGD --
      dist_op='EASGD'
      check_dir="temp_results/EASGD-V11.9.2-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
      c1=0.0; p1=0.0; p2=0.0; c2=0.43; batch_size=128
      exp_name="$dist_op-lr-$lr-comm=$g_comm=c2-$c2-m-$m-b-$batch_size"

      echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
      python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
        --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
        --batch_size $batch_size --lr $lr --c1 $c1 --c2 $c2 --p1 $p1 --p2 $p2 --mom $m \
        --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
        --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

      echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
      wait
    done
  done
done

# === VGG16 ===
m=0.9; minutes=20
dataset='cifar100'; model='vgg16'; datadir='./dataset'
for lr in 0.1 0.2; do
  for g_comm in 16 32; do
    for batch_size in 128 256; do
      for seed in 1 2 3 4; do
        l_comm=$(expr $g_comm)
        # -- VGG16: HSGD --
        dist_op='HSGD'
        for division in 'model' 'children'; do
          check_dir="temp_results/HSGD-V11.4-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
          gamma=0.1; time_gamma=$gamma; space_gamma=$gamma; beta=1.0; c2=0.1; la=0.1; p2=0.1; sp=0.1
          exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-ga-$gamma-la-$la-sp-$sp-m-$m-b-$batch_size-$division"

          echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
          python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
            --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
            --batch_size $batch_size --lr $lr --mom $m --beta $beta --la $la --p2 $p2 --c2 $c2 \
            --time_gamma $time_gamma --space_gamma $space_gamma --division $division --sp $sp \
            --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
            --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

          echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
          wait
        done

        # -- VGG16: EASGD --
        dist_op='EASGD'
        check_dir="temp_results/EASGD-V11.4-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        c1=0.0; p1=0.0; p2=0.0; c2=0.43
        exp_name="$dist_op-lr-$lr-comm=$g_comm=c2-$c2-m-$m-b-$batch_size"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
          --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
          --batch_size $batch_size --lr $lr --c1 $c1 --c2 $c2 --p1 $p1 --p2 $p2 --mom $m \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done
    done
  done
done

# === ResNet20 ===
m=0.9; minutes=12.5
dataset='cifar'; model='resnet20'; datadir='./dataset'
for lr in 0.2; do
  for g_comm in 16 32; do
    for batch_size in 128 256; do
      for seed in 1 2 3 4; do
        l_comm=$(expr $g_comm)
        # -- ResNet20: HSGD --
        dist_op='HSGD'
        for division in 'model' 'children'; do
          check_dir="temp_results/HSGD-V11.4-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
          gamma=0.1; time_gamma=$gamma; space_gamma=$gamma; beta=1.0; c2=0.1; la=0.1; p2=0.1; sp=0.1
          exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-ga-$gamma-la-$la-sp-$sp-m-$m-b-$batch_size-$division"

          echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
          python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
            --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
            --batch_size $batch_size --lr $lr --mom $m --beta $beta --la $la --p2 $p2 --c2 $c2 \
            --time_gamma $time_gamma --space_gamma $space_gamma --division $division --sp $sp \
            --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
            --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

          echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
          wait
        done

        # -- ResNet20: EASGD --
        dist_op='EASGD'
        check_dir="temp_results/EASGD-V11.4-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        c1=0.0; p1=0.0; p2=0.0; c2=0.43
        exp_name="$dist_op-lr-$lr-comm=$g_comm=c2-$c2-m-$m-b-$batch_size"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
          --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
          --batch_size $batch_size --lr $lr --c1 $c1 --c2 $c2 --p1 $p1 --p2 $p2 --mom $m \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done
    done
  done
done

# === CNN7 ===
m=0.9; minutes=12.5
dataset='cifar'; model='cnn7'; datadir='./dataset'
for lr in 0.01; do
  for g_comm in 16 32; do
    for batch_size in 128 256; do
      for seed in 1 2 3 4; do
        # -- CNN7: HSGD --
        dist_op='HSGD'
        check_dir="temp_results/HSGD-V11.4-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        for division in 'model'; do
          gamma=0.1; time_gamma=$gamma; space_gamma=$gamma; beta=1.0; c2=0.1; la=0.1; p2=0.1; sp=0.1
          exp_name="$dist_op-lr-$lr-comm-$g_comm-c2-$c2-p2-$p2-ga-$gamma-la-$la-m-$m-b-$batch_size-$division-$sp"

          echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
          python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
            --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
            --batch_size $batch_size --lr $lr --mom $m --beta $beta --la $la --p2 $p2 --c2 $c2 \
            --time_gamma $time_gamma --space_gamma $space_gamma --division $division --sp $sp \
            --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
            --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

          echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
          wait
        done

        # -- CNN7: EASGD --
        dist_op='EASGD'
        check_dir="temp_results/EASGD-V11.4-$dataset-$model-w$num_groups-$cur_group-$DATE-s$seed"
        c1=0.0; p1=0.0; p2=0.0; c2=0.43
        exp_name="$dist_op-lr-$lr-comm=$g_comm=c2-$c2-m-$m-b-$batch_size"

        echo "STARTING $dist_op-lr=$lr(comm=$g_comm)"
        python ./codes/main.py --distributed --l_comm $l_comm --g_comm $g_comm \
          --dist_optimizer $dist_op --datadir $datadir --dataset $dataset --model $model \
          --batch_size $batch_size --lr $lr --c1 $c1 --c2 $c2 --p1 $p1 --p2 $p2 --mom $m \
          --dist_ip $ip_addr --dist_port 2432 --num_groups $num_groups --cur_group $cur_group \
          --exp_name $exp_name --checkpoints_dir $check_dir --minutes $minutes

        echo "FINISHING $dist_op-lr=$lr(comm=$g_comm)"
        wait
      done
    done
  done
done