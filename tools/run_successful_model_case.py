#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind/start one normal model case through the completed successful startup route."""
import argparse
import copy
import json
from pathlib import Path
import secrets
import time
import urllib.parse

from build_performance_quantizer import record
from model_directory_readmission import rebind_directory
from mtp_shadow_host_check import require_profile as require_shadow_host_check,require_target_capture_profile,require_online_profile
from staged_self_upload import upload
from start_success_route import load,need,save
from success_case_control import build,complete,current_files,execute,lan_module,PHYSICAL


def headless_prefill_keys(effective,profile):
    if effective['kind']!='headless-model-audit' or profile.get('headless_audit_kind')!='P1-tail-eight':return set()
    proof=profile['P1_refinement'];need(record(proof['path'])==proof,'Exact P1 refinement receipt required')
    refinement=load(proof['path']);arm=profile['P1_arm'];scope=effective['overrides']['native_headless_model_audit']
    need(refinement['completed'] and refinement['actual_PS5_ABI_compiled'] and refinement['cold_output_tail_rows']==8 and
         len(refinement['new_selector_controls'])==16 and arm in ('control','candidate') and
         scope['kind']=='P1-tail-eight' and scope['requests']==3 and scope['cold_output_tail_rows']==8 and
         scope['later_output_selection_unchanged'] and scope['original_cold_retained_exact_prefix_sequence'] and
         type(effective['overrides']['native_P1_headless_arm']) is int and
         effective['overrides']['native_P1_headless_arm']==int(arm=='candidate'),
         'Only the source-bound eight-row P1 control or candidate selector is admitted')
    return {'native_P1_headless_arm'}


def metadata(lan,rows):
    with lan.ftplib.FTP() as ftp:
        ftp.connect(lan.HOST,2121,timeout=20);ftp.login();need(ftp.sendcmd('SELF')=='226 SELF transfer mode disabled','Raw transfer mode required')
        for row in rows:
            need(record(row['path'])=={k:row[k] for k in ('path','bytes','sha256')},'Pending metadata changed')
            lan.absent(row['remote'])
            with Path(row['path']).open('rb') as stream:reply=ftp.storbinary('STOR '+row['remote'],stream,65536)
            need(reply.startswith(('226 ','250 ')),'Metadata transfer incomplete')


def publish(lan,rows,plan,out,direct_staging=None):
    metadata(lan,rows[1:])
    def verify(capture,remote):
        need(remote==rows[0]['remote'],'Exact pending SELF required')
        need(not (out/'execution/execution.once.private.json').exists(),'A publication operation is never resubmitted')
        try:result=execute(lan,plan,out,60)
        except Exception:
            need((out/'execution/execution.once.private.json').exists(),'No submitted publication exists to collect')
            expected='/fs'+urllib.parse.quote(plan['log'],safe='/');deadline=time.monotonic()+90
            while True:
                raw=lan.web(expected,64<<20,8)
                if b'\nEND ' in raw:break
                need(time.monotonic()<deadline,'Publication completion unknown; retain the exact pending/canonical files');time.sleep(1)
            path=out/'collected-native.private.log';path.write_bytes(raw);result=complete(lan,plan,out,raw,path)
        need(result['operation_calls']==3,'All three startup publications required')
        return dict(whole_native_SHA256_identity_EOF_verified=True,all_reads_returned=True,
                    sha256=capture['sha256'],bytes=capture['bytes'])
    capture={k:rows[0][k] for k in ('path','bytes','sha256')}
    if direct_staging:
        from direct_self_staging import upload as direct_upload
        direct_upload(capture,rows[0]['remote'],out/'SELF-transfer',lan,verify,current_rows=plan['old_files'],**direct_staging)
    else:upload(capture,rows[0]['remote'],out/'SELF-transfer',lan,verify)


def start(args):
    if not args.package and (args.current/'provenance/current-package.private.json').is_file():
        args.package=args.current/'provenance/current-package.private.json'
    args.out.mkdir(parents=True,exist_ok=False)
    old=current_files(args.current);proof=load(args.model_proof);state_path=args.current/'active-console.private.json';state=load(state_path)
    need(not state.get('CPU_source_seal_owner') and not state.get('source_publication_owner'),
         'The active source IO owner must positively retire before model startup')
    need(state['original_restored'] and not state['native_running'] and not state['model_loaded'] and
         not state['unknown_completion'] and not state['current_boot_shader_CPU_proof_pending'],'Completed idle successful route required')
    image={k:old[0][k] for k in ('path','bytes','sha256')}
    if args.package:
        package=load(args.package);need(package['completed'] and package['normalized_SELF_roundtrip_equal'],'Qualified host SELF package required')
        image=package['SELF']
    if state.get('GPU_retirement_readmission_pending'):
        effective=package.get('effective_application_policy',{}) if args.package else {}
        audit_profile=load(effective['profile']['path']) if effective.get('profile') else {}
        need(audit_profile.get('headless_audit_kind')=='CPU-Direct-readmission' and audit_profile.get('unloaded_CPU_fixture') and
             audit_profile['overrides']['native_headless_model_audit']['early_return_before_model_source_initialization'] and
             audit_profile['overrides']['native_headless_model_audit']['GPU_calls']==0,
             'Only a source-bound early CPU Direct readmission may launch while GPU memory retirement admission is pending')
    dependency_proof=None
    if state.get('restored_required_bundle_inputs'):
        need(args.package and len(state['restored_required_bundle_inputs'])==3,
             'All restored live inputs and an explicitly rebound SELF are required')
        identity_audit=package.get('required_bundle_identity_audit',{})
        need(identity_audit.get('linked_definitions_verified')==3 and identity_audit.get('original_owner_unchanged') is True,
             'The actual linked SELF must contain the three authenticated fresh identities')
        dependency_proof=state['required_bundle_inputs']
        need(record(dependency_proof['path'])==dependency_proof,'Required live-input proof changed')
        dependencies=load(dependency_proof['path'])
        from retained_identity_proof import require_same_provider
        need(dependencies['completed'] and dependencies['live_native_metadata_verified'] and
             dependencies['physical_and_mounted_observations']==138 and
             require_same_provider(dependencies['identity_provider'],identity_audit['provider'],args.current),
             'The same linked data provider must match all 69 physically observed inputs')
    need(record(image['path'])==image,'Selected SELF changed')
    run=secrets.token_hex(16);nonce=secrets.token_hex(16);report='/app0/qwen-runtime/plan-'+run+'.json'
    policy=load(args.current/'qwen-runtime/development.json');app=load(args.current/'qwen-runtime/app.json')
    if args.package and package.get('effective_application_policy'):
        effective=package['effective_application_policy'];profile=effective['profile']
        need(record(profile['path'])==profile,'Compiled effective application policy changed')
        compiled_profile=load(profile['path'])
        from iq2_up_model_scope import require_cache_layout
        require_cache_layout(compiled_profile)
        if compiled_profile.get('headless_audit_kind')=='S1-MTP-shadow':
            require_shadow_host_check(compiled_profile)
            need(compiled_profile.get('successful_MTP_contract_verified') is True and
                 compiled_profile.get('actual_legacy_policy_validator_passed') is True,
                 'Unqualified MTP context/rollback/CPU-check providers must not launch')
        if compiled_profile.get('headless_audit_kind')=='S1-target-hidden-capture-audit':require_target_capture_profile(compiled_profile)
        if compiled_profile.get('headless_audit_kind')=='S1-persistent-MTP-online':require_online_profile(compiled_profile)
        keys={'native_next_five_normal'} if effective['kind']=='R1-direct' else {'native_next_five_normal','native_resident_main_SELF'}
        if effective['kind']=='Q1-shared':keys.add('native_shared_Q4')
        if effective['kind']=='Q2-calibration':keys.add('native_activation_capture')
        if effective['kind']=='Q2-IQ2-fixture':keys.add('native_IQ2_fixture')
        if effective['kind']=='headless-model-audit':keys.add('native_headless_model_audit')
        keys |= headless_prefill_keys(effective,compiled_profile)
        if effective['kind']=='P1-cold-prefill':
            checked=compiled_profile['P1_refinement'];need(record(checked['path'])==checked,'P1 phase source controls changed')
            checked=load(checked['path']);arm=compiled_profile['P1_arm']
            need(checked['completed'] and checked['actual_PS5_ABI_compiled'] and len(checked['new_selector_controls'])==16 and
                 checked['entries'][arm]['entry']==compiled_profile['entry_artifact'] and
                 checked['entries'][arm]['source']==compiled_profile['source'],
                 'Exact compiled P1 request scope and real ABI controls required')
        need(effective['kind'] in ('R1-direct','CPU-SELF-window','P1-cold-prefill','Q1-shared','Q2-calibration','Q2-IQ2-fixture','headless-model-audit') and set(effective['overrides'])==keys,
             'Only an explicitly compiled token-durability or smaller CPU SELF scope is admitted here')
        policy.update(effective['overrides'])
    gate=rebind_directory(policy['native_first_generation_validation'],proof,proof['current_boot'])
    if args.package and 'model_layer' in package.get('effective_application_policy',{}):
        layer=package['effective_application_policy']['model_layer'];publication=layer['publication']
        need(record(publication['path'])==publication and load(publication['path'])['completed'] and
             layer['parent_recipe_sha256']==gate['model_receipt_sha256'] and
             record(layer['model_receipt']['path'])==layer['model_receipt'],
             'The exact sealed additional layer over the admitted current model is required')
        if layer['kind']=='additional-shared-Q4':source_key='shared_Q4_source_integrity'
        else:
            need((layer['kind'],compiled_profile['headless_audit_kind']) in
                 (('IQ2-Up','Q2-IQ2-Up-model'),('IQ2-Gate-Up','Q2-IQ2-Gate-Up-model'),('IQ2-Down','Q3-IQ2-Down-model')) and
                 effective['kind']=='headless-model-audit' and
                 compiled_profile['model_layer']==layer and load(publication['path'])['whole_new_bytes_and_all_parent_identities_qualified'],
                 'The exact bounded compiled IQ2 Up model layer is required')
            source_key='precision_source_integrity'
        gate.update(model_receipt_bytes=layer['model_receipt']['bytes'],model_receipt_sha256=layer['model_receipt']['sha256'])
        gate[source_key]=layer['source_policy']
        app['model_receipt']=layer['application_model_receipt']
    gate.update(run_id=run,candidate_SELF_bytes=image['bytes'],candidate_SELF_sha256=image['sha256'])
    policy['native_first_generation_validation']=gate
    shader=state['successful_route_20261102']['current_boot_shader_CPU']
    need(record(shader['path'])['sha256']==shader['report_sha256'] and record(shader['path'])['bytes']==shader['report_bytes'],'Current-boot original shader proof changed')
    prior=policy['native_shader_storage']['prior_native_CPU']
    prior.update({k:shader[k] for k in ('report_path','report_bytes','report_sha256','pid','run_id')})
    prior['all_original_assets_completed_on_this_boot']=True
    resident=policy['native_resident_launch_integrity'];resident.update(run_id=run,nonce=nonce,receipt_path='/app0/qwen-runtime/resident-launch-'+run+'.json')
    app.update(admission_report=report,clock_calibration=load(args.clock))
    app_path=args.out/'app.json';policy_path=args.out/'development.json'
    save(app_path,app)
    compact_policy = args.package and (
        package.get('effective_application_policy',{}).get('kind')=='Q1-shared' or
        package.get('effective_application_policy',{}).get('model_layer',{}).get('kind') in
        ('IQ2-Up','IQ2-Gate-Up','IQ2-Down'))
    if compact_policy:
        with policy_path.open('x',encoding='utf-8',newline='\n') as stream:
            stream.write(json.dumps(policy,separators=(',',':'))+'\n')
    else:save(policy_path,policy)
    need(policy_path.stat().st_size<=1<<20,'The complete startup policy must fit the unchanged native metadata bound')
    updates=[dict(image,remote=old[0]['remote']),dict(record(app_path),remote=old[1]['remote']),dict(record(policy_path),remote=old[2]['remote'])]
    selected={r['remote']:r for r in updates};new=[selected.get(r['remote'],r) for r in old]
    staging='/data/ai/moss-qwen-case-'+run
    pending=[dict(r,target=r['remote'],remote=staging+('-candidate-SELF.bin' if i==0 else '-'+str(i)+'.json')) for i,r in enumerate(updates)]
    publication=build(args.workspace,args.mount_plan,old,new,pending,'publish',args.out/'publication')
    launcher=build(args.workspace,args.mount_plan,new,new,[],'launch',args.out/'launch',resident=resident)
    plan=dict(completed=True,run_id=run,SELF=image,old_files=old,new_files=new,pending=pending,report=report,
        package=record(args.package) if args.package else None,
        model_proof=record(args.model_proof),shader_CPU_proof=shader,clock=record(args.clock),
        required_bundle_inputs=dependency_proof,
        publication=record(args.out/'publication/plan.private.json'),launch=record(args.out/'launch/plan.private.json'),
        title_launches_maximum=1,initializer_requests=0,automatic_retries=0,ordinary_close_and_original_restore_required=True)
    save(args.out/'plan.private.json',plan)
    if not args.execute:print('Normal model case prepared; PS5 operations=0');return
    state['active_successful_native_case']=dict(plan=record(args.out/'plan.private.json'),run_id=run,phase='publication')
    state['state']='normal_model_case_publication_in_progress';state_path.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    direct=dict(workspace=args.workspace,mount_plan=args.mount_plan,qualified=args.direct_staging_proof) if getattr(args,'direct_staging_proof',None) else None
    lan=lan_module();publish(lan,pending,publication,args.out/'publication',direct_staging=direct)
    state.update(state='normal_model_case_published_launch_pending',original_restored=False,temporary_installed_SELF=image)
    state['active_successful_native_case']['phase']='launch';state_path.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    result=execute(lan,launcher,args.out/'launch')
    need(result['operation_calls']==1 and result['app_id']>0,'One accepted ordinary normal launch required')
    state.update(state='normal_model_case_launch_accepted_completion_pending',native_running=True,unknown_completion=True)
    state['active_successful_native_case'].update(phase='native-start-pending',app_id=result['app_id'])
    state_path.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(launch_accepted=True,app_id=result['app_id'],native_identity_and_completion_pending=True,
                         initializer_requests=0,automatic_retries=0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('workspace','current','mount-plan','model-proof','clock','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--package',type=Path)
    parser.add_argument('--direct-staging-proof',type=Path,help='Opt in to a separately qualified bounded Direct SELF receiver')
    parser.add_argument('--execute',action='store_true')
    start(parser.parse_args())


if __name__=='__main__':main()
