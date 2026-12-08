#!/usr/bin/env bash
# Creates everything the backend needs on AWS, with the AWS CLI. Safe to rerun:
# each step skips what already exists.
#
#   BUDGET_EMAIL=you@example.com bash infra/aws_setup.sh
#
# Needs: AWS CLI v2 logged in (aws login), Docker, and YOUTUBE_API_KEY in .env.
# Creates, in us-east-1, for about $20 a month:
#   - a monthly cost budget that emails BUDGET_EMAIL at 50% and when the forecast passes 100%
#   - an ECR repository for the image, keeping the last 5 images
#   - the YouTube API key as an encrypted SSM parameter
#   - a CloudWatch log group, 14 days of logs
#   - an EC2 t3.small running the image with Docker, on a fixed (Elastic) IP,
#     reachable only from CloudFront, no SSH: it is managed through SSM
#   - a CloudFront distribution, which gives the HTTPS URL the extension calls
#   - an IAM role GitHub Actions assumes with OIDC to push images and deploy
set -euo pipefail

REGION=us-east-1
APP=ai-slop-detector
GITHUB_REPO=HarshveerThind/ai-slop-detector
BUDGET_USD=${BUDGET_USD:-30}
INSTANCE_TYPE=t3.small      # 2 vCPU, 2 GB. A scan with audio peaks at about 1.1 GB
DISK_GB=30                  # the image is about 4 GB unpacked, with room for the next one
PARAM=/$APP/youtube-api-key
LOG_GROUP=/ec2/$APP

export AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION AWS_PAGER=""
# Git Bash on Windows rewrites arguments that start with / (like /ai-slop-detector/...)
# into Windows paths before the AWS CLI sees them. This turns that off.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"
cd "$(dirname "$0")/.."

: "${BUDGET_EMAIL:?Set BUDGET_EMAIL to the address that should get cost alerts}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com
ECR_URI=$REGISTRY/$APP
echo "Account $ACCOUNT, region $REGION"

exists() { "$@" > /dev/null 2>&1; }

# ---------- budget ----------
if exists aws budgets describe-budget --account-id "$ACCOUNT" --budget-name "$APP-monthly"; then
  echo "budget: exists"
else
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget "{\"BudgetName\":\"$APP-monthly\",\"BudgetLimit\":{\"Amount\":\"$BUDGET_USD\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
    --notifications-with-subscribers "[
      {\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":50,\"ThresholdType\":\"PERCENTAGE\"},
       \"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]},
      {\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100,\"ThresholdType\":\"PERCENTAGE\"},
       \"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]}]"
  echo "budget: created, \$$BUDGET_USD a month"
fi

# ---------- ECR ----------
if exists aws ecr describe-repositories --repository-names "$APP"; then
  echo "ecr: exists"
else
  aws ecr create-repository --repository-name "$APP" \
    --image-scanning-configuration scanOnPush=true > /dev/null
  aws ecr put-lifecycle-policy --repository-name "$APP" --lifecycle-policy-text \
    '{"rules":[{"rulePriority":1,"description":"keep the last 5 images","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":5},"action":{"type":"expire"}}]}' > /dev/null
  echo "ecr: created"
fi

# ---------- the API key, never printed ----------
KEY=$(grep -E '^YOUTUBE_API_KEY=' .env | head -1 | cut -d= -f2- | tr -d '\r" ')
[ -n "$KEY" ] || { echo "YOUTUBE_API_KEY is missing from .env"; exit 1; }
aws ssm put-parameter --name "$PARAM" --type SecureString --value "$KEY" --overwrite > /dev/null
unset KEY
PARAM_ARN=arn:aws:ssm:$REGION:$ACCOUNT:parameter$PARAM
echo "ssm: $PARAM stored"

# ---------- logs ----------
if [ -z "$(aws logs describe-log-groups --log-group-name-prefix "$LOG_GROUP" --query "logGroups[?logGroupName=='$LOG_GROUP'].logGroupName" --output text)" ]; then
  aws logs create-log-group --log-group-name "$LOG_GROUP"
fi
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 14
echo "logs: $LOG_GROUP"

# ---------- IAM ----------
role() {  # role NAME TRUST_JSON
  if exists aws iam get-role --role-name "$1"; then
    aws iam update-assume-role-policy --role-name "$1" --policy-document "$2"
  else
    aws iam create-role --role-name "$1" --assume-role-policy-document "$2" > /dev/null
  fi
  echo "iam: role $1"
}

# the server: pull images, read the key, write logs, be managed through SSM
EC2_ROLE=$APP-ec2
role "$EC2_ROLE" '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name "$EC2_ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam attach-role-policy --role-name "$EC2_ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam put-role-policy --role-name "$EC2_ROLE" --policy-name app --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":\"ssm:GetParameter\",\"Resource\":\"$PARAM_ARN\"},
    {\"Effect\":\"Allow\",\"Action\":[\"logs:CreateLogStream\",\"logs:PutLogEvents\"],
     \"Resource\":\"arn:aws:logs:$REGION:$ACCOUNT:log-group:$LOG_GROUP:*\"}]}"
if ! exists aws iam get-instance-profile --instance-profile-name "$EC2_ROLE"; then
  aws iam create-instance-profile --instance-profile-name "$EC2_ROLE" > /dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$EC2_ROLE" --role-name "$EC2_ROLE"
  sleep 10   # new instance profiles take a moment before EC2 accepts them
fi

# GitHub Actions logs in with a short lived OIDC token, so no AWS keys live in GitHub.
# Only pushes to main of this repository can assume the deploy role.
OIDC_ARN=arn:aws:iam::$ACCOUNT:oidc-provider/token.actions.githubusercontent.com
if ! exists aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN"; then
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com > /dev/null
fi
echo "iam: GitHub OIDC provider"

DEPLOY_ROLE=$APP-github-deploy
# GitHub's token names the repository with its owner and repository IDs, like
# repo:owner@123/name@456:ref:refs/heads/main. The IDs never change, so a new
# repository that takes the same name later cannot deploy. The older form
# without IDs is accepted too.
GITHUB_IDS=$(curl -fsS "https://api.github.com/repos/$GITHUB_REPO" \
  | python -c "import json, sys; d = json.load(sys.stdin); print(d['owner']['id'], d['id'])")
read -r OWNER_ID REPO_ID <<< "$GITHUB_IDS"
SUB_WITH_IDS="repo:${GITHUB_REPO%%/*}@$OWNER_ID/${GITHUB_REPO##*/}@$REPO_ID:ref:refs/heads/main"
role "$DEPLOY_ROLE" "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",
  \"Principal\":{\"Federated\":\"$OIDC_ARN\"},\"Action\":\"sts:AssumeRoleWithWebIdentity\",
  \"Condition\":{\"StringEquals\":{\"token.actions.githubusercontent.com:aud\":\"sts.amazonaws.com\",
  \"token.actions.githubusercontent.com:sub\":[\"$SUB_WITH_IDS\",\"repo:$GITHUB_REPO:ref:refs/heads/main\"]}}}]}"
aws iam put-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":\"ecr:GetAuthorizationToken\",\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"ecr:BatchCheckLayerAvailability\",\"ecr:BatchGetImage\",
      \"ecr:GetDownloadUrlForLayer\",\"ecr:InitiateLayerUpload\",\"ecr:UploadLayerPart\",
      \"ecr:CompleteLayerUpload\",\"ecr:PutImage\"],
     \"Resource\":\"arn:aws:ecr:$REGION:$ACCOUNT:repository/$APP\"},
    {\"Effect\":\"Allow\",\"Action\":\"ec2:DescribeInstances\",\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":\"ssm:SendCommand\",
     \"Resource\":\"arn:aws:ssm:$REGION::document/AWS-RunShellScript\"},
    {\"Effect\":\"Allow\",\"Action\":\"ssm:SendCommand\",\"Resource\":\"arn:aws:ec2:$REGION:$ACCOUNT:instance/*\",
     \"Condition\":{\"StringEquals\":{\"ssm:resourceTag/App\":\"$APP\"}}},
    {\"Effect\":\"Allow\",\"Action\":[\"ssm:GetCommandInvocation\",\"ssm:ListCommandInvocations\"],\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":\"cloudfront:ListDistributions\",\"Resource\":\"*\"}]}"
echo "iam: deploy role $DEPLOY_ROLE"

# ---------- image ----------
TAG=$(git rev-parse --short HEAD)
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
docker build --build-arg BUILDKIT_INLINE_CACHE=1 -t "$ECR_URI:$TAG" -t "$ECR_URI:latest" .
docker push "$ECR_URI:$TAG"
docker push "$ECR_URI:latest"
echo "image: $ECR_URI:$TAG"

# ---------- network: only CloudFront can reach the server ----------
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$APP" Name=vpc-id,Values="$VPC" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name "$APP" --vpc-id "$VPC" \
    --description "HTTP from CloudFront only" --query GroupId --output text)
  CF_PREFIX=$(aws ec2 describe-managed-prefix-lists \
    --filters Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing \
    --query 'PrefixLists[0].PrefixListId' --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG" --ip-permissions \
    "IpProtocol=tcp,FromPort=80,ToPort=80,PrefixListIds=[{PrefixListId=$CF_PREFIX,Description=CloudFront}]" > /dev/null
fi
echo "network: security group $SG"

# ---------- the server ----------
# deploy.sh pulls an image tag and swaps the running container. GitHub Actions
# runs it through SSM on every deploy, and the first boot runs it with latest.
USER_DATA=$(cat <<EOF
#!/bin/bash
set -euo pipefail
dnf install -y docker
systemctl enable --now docker
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile swap swap defaults 0 0' >> /etc/fstab
fi
mkdir -p /opt/$APP
cat > /opt/$APP/deploy.sh <<'DEPLOY'
#!/bin/bash
set -euo pipefail
TAG=\${1:-latest}
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $REGISTRY
docker pull $ECR_URI:\$TAG
umask 077
printf 'YOUTUBE_API_KEY=%s\n' "\$(aws ssm get-parameter --region $REGION --name $PARAM \
  --with-decryption --query Parameter.Value --output text)" > /opt/$APP/env
docker rm -f $APP > /dev/null 2>&1 || true
docker run -d --name $APP --restart always -p 80:8000 --env-file /opt/$APP/env \
  --log-driver awslogs --log-opt awslogs-region=$REGION --log-opt awslogs-group=$LOG_GROUP \
  $ECR_URI:\$TAG > /dev/null
for i in \$(seq 90); do
  if curl -fs localhost/health; then
    echo
    docker image prune -af > /dev/null
    exit 0
  fi
  sleep 2
done
echo "the new container did not become healthy"
docker logs --tail 50 $APP || true
exit 1
DEPLOY
chmod 700 /opt/$APP/deploy.sh
/opt/$APP/deploy.sh latest
EOF
)

INSTANCE=$(aws ec2 describe-instances --filters Name=tag:App,Values="$APP" \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$INSTANCE" = "None" ]; then
  AMI=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)
  INSTANCE=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
    --iam-instance-profile Name="$EC2_ROLE" --security-group-ids "$SG" \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=2 \
    --block-device-mappings "[{\"DeviceName\":\"/dev/xvda\",\"Ebs\":{\"VolumeSize\":$DISK_GB,\"VolumeType\":\"gp3\",\"Encrypted\":true}}]" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$APP},{Key=App,Value=$APP}]" \
    --user-data "$USER_DATA" --query 'Instances[0].InstanceId' --output text)
  echo "ec2: launched $INSTANCE, waiting for it to run"
  aws ec2 wait instance-running --instance-ids "$INSTANCE"
fi
echo "ec2: $INSTANCE"

# a fixed IP, so the CloudFront origin never changes when the instance restarts
EIP_ALLOC=$(aws ec2 describe-addresses --filters Name=tag:App,Values="$APP" \
  --query 'Addresses[0].AllocationId' --output text)
if [ "$EIP_ALLOC" = "None" ]; then
  EIP_ALLOC=$(aws ec2 allocate-address --domain vpc \
    --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=App,Value=$APP}]" \
    --query AllocationId --output text)
fi
aws ec2 associate-address --instance-id "$INSTANCE" --allocation-id "$EIP_ALLOC" > /dev/null
EIP=$(aws ec2 describe-addresses --allocation-ids "$EIP_ALLOC" --query 'Addresses[0].PublicIp' --output text)
ORIGIN=ec2-${EIP//./-}.compute-1.amazonaws.com
echo "ec2: fixed IP $EIP, $ORIGIN"

# ---------- CloudFront: the HTTPS URL ----------
CACHING_DISABLED=4135ea2d-6df8-44a3-9df3-4b5a84be39ad        # managed cache policy
ALL_VIEWER_EXCEPT_HOST=b689b0a8-53d0-40ab-baf2-68738e2966ac  # managed origin request policy
DIST_DOMAIN=$(aws cloudfront list-distributions \
  --query "DistributionList.Items[?Comment=='$APP'].DomainName | [0]" --output text)
if [ "$DIST_DOMAIN" = "None" ] || [ -z "$DIST_DOMAIN" ]; then
  DIST_DOMAIN=$(aws cloudfront create-distribution --distribution-config "{
    \"CallerReference\":\"$APP-$(date +%s)\",\"Comment\":\"$APP\",\"Enabled\":true,
    \"PriceClass\":\"PriceClass_100\",\"HttpVersion\":\"http2\",
    \"Origins\":{\"Quantity\":1,\"Items\":[{\"Id\":\"ec2\",\"DomainName\":\"$ORIGIN\",
      \"CustomOriginConfig\":{\"HTTPPort\":80,\"HTTPSPort\":443,\"OriginProtocolPolicy\":\"http-only\",
        \"OriginReadTimeout\":60,\"OriginKeepaliveTimeout\":5}}]},
    \"DefaultCacheBehavior\":{\"TargetOriginId\":\"ec2\",\"ViewerProtocolPolicy\":\"redirect-to-https\",
      \"AllowedMethods\":{\"Quantity\":7,\"Items\":[\"GET\",\"HEAD\",\"OPTIONS\",\"PUT\",\"POST\",\"PATCH\",\"DELETE\"],
        \"CachedMethods\":{\"Quantity\":2,\"Items\":[\"GET\",\"HEAD\"]}},
      \"CachePolicyId\":\"$CACHING_DISABLED\",\"OriginRequestPolicyId\":\"$ALL_VIEWER_EXCEPT_HOST\",
      \"Compress\":true}}" --query Distribution.DomainName --output text)
  echo "cloudfront: created, it takes about 5 to 10 minutes to go live"
fi

echo
echo "Deploy role for GitHub Actions: arn:aws:iam::$ACCOUNT:role/$DEPLOY_ROLE"
echo "Instance: $INSTANCE"
echo "API URL: https://$DIST_DOMAIN"
