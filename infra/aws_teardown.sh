#!/usr/bin/env bash
# Deletes everything infra/aws_setup.sh created, so the AWS bill for this
# project drops to $0. Stopping the server is not enough: its disk and fixed IP
# still cost about $6 a month while it is stopped.
#
#   bash infra/aws_teardown.sh
#
# Asks you to type the app name before deleting anything.
set -uo pipefail   # no -e: keep going past things that are already gone

REGION=us-east-1
APP=ai-slop-detector
export AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION AWS_PAGER=""
# Git Bash on Windows would rewrite /ec2/... style names into Windows paths
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"

ACCOUNT=$(aws sts get-caller-identity --query Account --output text) || exit 1
echo "This deletes the $APP server, its HTTPS URL, image registry, stored API key,"
echo "logs, IAM roles and budget in account $ACCOUNT ($REGION). It cannot be undone."
read -r -p "Type $APP to continue: " answer
[ "$answer" = "$APP" ] || { echo "Nothing deleted."; exit 1; }

step() { echo "-- $*"; }

# CloudFront first: a distribution must be disabled, and fully deployed as
# disabled, before it can be deleted. That takes a few minutes.
DIST=$(aws cloudfront list-distributions --query "DistributionList.Items[?Comment=='$APP'].Id | [0]" --output text)
if [ -n "$DIST" ] && [ "$DIST" != "None" ]; then
  step "disabling CloudFront $DIST"
  CONFIG=$(mktemp)
  ETAG=$(aws cloudfront get-distribution-config --id "$DIST" --query ETag --output text)
  aws cloudfront get-distribution-config --id "$DIST" --query DistributionConfig --output json \
    | sed 's/"Enabled": true/"Enabled": false/' > "$CONFIG"
  # on Windows the AWS CLI needs the Windows form of the temp file's path
  CONFIG_PATH=$(cygpath -m "$CONFIG" 2>/dev/null || echo "$CONFIG")
  aws cloudfront update-distribution --id "$DIST" --if-match "$ETAG" \
    --distribution-config "file://$CONFIG_PATH" > /dev/null
  rm -f "$CONFIG"
  step "waiting for CloudFront to finish disabling, a few minutes"
  aws cloudfront wait distribution-deployed --id "$DIST"
  ETAG=$(aws cloudfront get-distribution --id "$DIST" --query ETag --output text)
  aws cloudfront delete-distribution --id "$DIST" --if-match "$ETAG" && step "deleted CloudFront"
fi

INSTANCES=$(aws ec2 describe-instances --filters Name=tag:App,Values="$APP" \
  Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text)
if [ -n "$INSTANCES" ]; then
  step "terminating $INSTANCES"
  aws ec2 terminate-instances --instance-ids $INSTANCES > /dev/null
  aws ec2 wait instance-terminated --instance-ids $INSTANCES
fi

for ALLOC in $(aws ec2 describe-addresses --filters Name=tag:App,Values="$APP" --query 'Addresses[].AllocationId' --output text); do
  aws ec2 release-address --allocation-id "$ALLOC" && step "released fixed IP $ALLOC"
done

SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$APP" --query 'SecurityGroups[0].GroupId' --output text)
[ "$SG" != "None" ] && aws ec2 delete-security-group --group-id "$SG" && step "deleted security group $SG"

aws ecr delete-repository --repository-name "$APP" --force > /dev/null 2>&1 && step "deleted ECR repository"
aws ssm delete-parameter --name "/$APP/youtube-api-key" 2>/dev/null && step "deleted the stored API key"
aws logs delete-log-group --log-group-name "/ec2/$APP" 2>/dev/null && step "deleted logs"

delete_role() {
  for p in $(aws iam list-attached-role-policies --role-name "$1" --query 'AttachedPolicies[].PolicyArn' --output text 2>/dev/null); do
    aws iam detach-role-policy --role-name "$1" --policy-arn "$p"
  done
  for p in $(aws iam list-role-policies --role-name "$1" --query 'PolicyNames' --output text 2>/dev/null); do
    aws iam delete-role-policy --role-name "$1" --policy-name "$p"
  done
  aws iam delete-role --role-name "$1" 2>/dev/null && step "deleted role $1"
}
aws iam remove-role-from-instance-profile --instance-profile-name "$APP-ec2" --role-name "$APP-ec2" 2>/dev/null
aws iam delete-instance-profile --instance-profile-name "$APP-ec2" 2>/dev/null && step "deleted instance profile"
delete_role "$APP-ec2"
delete_role "$APP-github-deploy"

# the GitHub OIDC provider is shared by every repository in the account, so it
# only goes when no other role trusts it
OIDC_ARN=arn:aws:iam::$ACCOUNT:oidc-provider/token.actions.githubusercontent.com
if ! aws iam list-roles --query 'Roles[].AssumeRolePolicyDocument' --output json | grep -q "token.actions.githubusercontent.com"; then
  aws iam delete-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" 2>/dev/null \
    && step "deleted the GitHub OIDC provider"
fi

aws budgets delete-budget --account-id "$ACCOUNT" --budget-name "$APP-monthly" 2>/dev/null && step "deleted budget"
echo "Done. Nothing from $APP is left running or billing."
