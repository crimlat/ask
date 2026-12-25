from correlation import subjects,contrasts,pd,np,sys,NETWORKS
def compare(first,second,clinical):
    u,g,x=subjects(first)
    v,h,y=subjects(second)
    if not np.array_equal(u,v) or not np.array_equal(g,h):raise ValueError('Unpaired inputs')
    d=pd.read_csv(clinical,dtype={'subject_uid':str}).set_index('subject_uid',verify_integrity=True).loc[u].assign(group=g)
    d['avg']=(d.RT+d.RT2)/2
    d['diff']=d.RT2-d.RT
    rows=[]
    for label,values,extra in [('congruent',x,['RT']),('change',y-x,['avg','diff'])]:
        m=values.mean(-1)
        for name,a in zip(['Global']+NETWORKS,np.c_[m.mean(1),m].T):
            for adjust in [[],extra]:
                rows.append(contrasts(d,a,adjust).assign(endpoint=label,network=name,RT_adjusted=bool(adjust)))
    return pd.concat(rows,ignore_index=True)
if __name__=='__main__':
    compare(*sys.argv[1:4]).to_csv(sys.argv[4],index=False)
