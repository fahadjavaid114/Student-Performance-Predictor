import io
import numpy as np
import pandas as pd
import pytest
from data import clean_sheets, read_workbook, create_sample_data, model_features
from modeling import split_marks, make_model, metrics, dummy_metrics


def test_excel_privacy_and_missing_grades():
    raw = pd.DataFrame({'row':[1,2,'Total'], 'name':['Fake A','Fake B',''],
                        'roll':[999,888,0], 'As:1':[4,5,9], 'Final':[7,None,7],
                        'Final:1':[2,1,3], 'Proj:2':[4,1,5]})
    buf=io.BytesIO()
    raw.to_excel(buf,index=False,engine='xlsxwriter')
    buf.seek(0)
    result=read_workbook(buf)
    assert list(result)==['As:1','FinalExam']
    assert len(result)==2 and pd.isna(result.FinalExam.iloc[1])
    assert list(clean_sheets({'first':raw,'second':raw}))==['As:1','FinalExam']


def test_synthetic_repeatable_leakage_rules():
    df=create_sample_data()
    pd.testing.assert_frame_equal(df,create_sample_data())
    assert 'FinalExam' not in model_features(df,'Midterm1')
    assert 'Midterm2' not in model_features(df,'Midterm1')
    assert 'As:6' not in model_features(df,'Midterm1')
    assert 'Proj' not in model_features(df,'FinalExam')
    assert 'Midterm1' in model_features(df,'Midterm2')


@pytest.mark.parametrize('name',['Linear Regression','Polynomial Regression (Degree 2)'])
def test_models_hold_out_missing_target(name):
    df=create_sample_data()
    df.loc[0,'FinalExam']=np.nan
    df.loc[1,'As:1']=np.nan
    Xtr,Xte,ytr,yte=split_marks(df,['As:1','Midterm1'],'FinalExam')
    assert len(Xtr)+len(Xte)==len(df)-1
    assert not ytr.isna().any() and not yte.isna().any()
    model=make_model(name).fit(Xtr,ytr)
    result=metrics(yte,model.predict(Xte))
    assert np.isfinite(list(result.values())).all()
    assert dummy_metrics(Xtr,Xte,ytr,yte)['MAE']>=0


def test_small_input_rejected():
    with pytest.raises(ValueError):
        split_marks(create_sample_data().head(2),['As:1'],'FinalExam')
