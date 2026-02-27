"""
# These are function developed by me to perform several day to day tasks.
# They are part of the repository adlmutilities, available at the repository
# link below.
#   Author: André Da Luz Moreira
#   Date: 2025.02
#   Repository: https://github.com/deconildo/MyPythonUtilities.git
#   License: Affero-GPL-3.0-or-later
"""
# =============================================================================
# IMPORT
# =============================================================================
import numpy as np
from scipy import stats

# =============================================================================
# MY FUNCTIONS
# =============================================================================
class Object(object):
    pass

def printGroupDescStats(groupData, inclPerc=False, inclConf=False,
                                prec=4, length=12, printText=False, breakLine=True):
    prec = str(prec)
    groupDesc = groupData.describe()
    textVariable = ""


    headStr = "|"
    headStr += "N |".rjust(8)
    headStr += "Mean |".rjust(length)
    headStr += "Std.Dev. |".rjust(length)
    headStr += "St.Er.Mean |".rjust(length)
    headStr += "Minimum |".rjust(length)
    headStr += "Maximum |".rjust(length)
    if inclPerc:
        headStr += "25% Perc. |".rjust(length)
        headStr += "50% Perc. |".rjust(length)
        headStr += "75% Perc. |".rjust(length)
    if inclConf:
        headStr += "95% Conf. ".center(2*length-1) + "|"

    if breakLine:
        textVariable = "\n"
    else:
        textVariable = ""
    textVariable += " "*4 + '-'*len(headStr)
    textVariable += "\n" + " "*4 + headStr

    lowStr = "|"
    lowStr += (("%d |") % groupDesc["count"]).rjust(8)
    lowStr += (("%0." + prec + "f |") % groupDesc["mean"]).rjust(length)
    lowStr += (("%0." + prec + "f |") % groupDesc["std"]).rjust(length)
    lowStr += (("%0." + prec + "f |") % groupData.sem()).rjust(length)
    lowStr += (("%0." + prec + "f |") % groupDesc["min"]).rjust(length)
    lowStr += (("%0." + prec + "f |") % groupDesc["max"]).rjust(length)
    if inclPerc:
        lowStr += (("%0." + prec + "f |") % groupDesc["25%"]).rjust(length)
        lowStr += (("%0." + prec + "f |") % groupDesc["50%"]).rjust(length)
        lowStr += (("%0." + prec + "f |") % groupDesc["75%"]).rjust(length)
    if inclConf:
        ci = stats.t.interval(confidence=0.95, df=(groupDesc["count"]-1), loc=groupDesc["mean"], scale=groupData.sem())
        lowStr += (("%0." + prec + "f ,") % (ci[0])).rjust(length)
        lowStr += (("%0." + prec + "f |") % (ci[1])).rjust(length)

    textVariable += "\n" + " "*4 + lowStr
    textVariable += "\n" + " "*4 + '-'*len(headStr)

    if printText:
        print(textVariable)

    return textVariable

def oneSampleTest(groupData, meanTest,
                  prec=4, length=12, printText=False):
    prec = str(prec)
    groupDesc = groupData.describe()
    textVariable = ""

    test = stats.ttest_1samp(a=groupData, popmean=meanTest)

    line1 = "|" + " |".rjust(length)
    line2 = "|" + "t |".rjust(length)
    line3 = "|" +  (("%0." + prec + "f |") % test.statistic).rjust(length)

    line1 += " |".rjust(length)
    line2 += "df |".rjust(length)
    line3 +=  (("%0." + prec + "f |") % test.df).rjust(length)

    line1 += "Sign.".center(length-1) + "|"
    line2 += "p (2s) |".rjust(length)
    line3 +=  (("%0." + prec + "f |") % test.pvalue).rjust(length)

    line1 += "95% Conf. Interval".center(2*length-1) + "|"
    line2 += "Lower |".rjust(length) + "Upper |".rjust(length)
    ci = test.confidence_interval(confidence_level=0.95)
    line3 +=  (("%0." + prec + "f |") % ci[0]).rjust(length)
    line3 +=  (("%0." + prec + "f |") % ci[1]).rjust(length)



    textVariable = ""
    textVariable += "\n" + " "*4 + '-'*len(line3)
    textVariable += "\n" + " "*4 + "|" + (("Test Value = %0." + prec + "f") % meanTest).center(len(line3)-2) + "|"
    textVariable += "\n" + " "*4 + line1
    textVariable += "\n" + " "*4 + line2
    textVariable += "\n" + " "*4 + '-'*len(line3)
    textVariable += "\n" + " "*4 + line3
    textVariable += "\n" + " "*4 + '-'*len(line3)

    if printText:
        print(textVariable)

    return textVariable

def pairedSampleTest(pairLeft, pairRight):
    desc1 = pairLeft.describe()
    desc2 = pairRight.describe()
    n1 = desc1["count"]
    n2 = desc2["count"]
    if n1 == n2:
        df = n1-1
    else:
        return "ERROR: n1 and n2 are not equal."
    descBoth = (pairLeft-pairRight).describe()
    v1 = np.var(pairLeft, axis=0, ddof=1)
    v2 = np.var(pairRight, axis=0, ddof=1)
    vn1 = v1 / n1
    vn2 = v2 / n2
    se = (pairLeft-pairRight).sem()

    meanDiff = descBoth["mean"]
    denom = np.sqrt(vn1 + vn2)

    ci1 = stats.t.interval(confidence=0.95, df=df, loc=meanDiff, scale=se)

    # print("df = %d, meanDiff = %04f, CI = (%04f, %04f)" % (df, meanDiff, ci[0], ci[1]))
    print(df,meanDiff,denom, ci1,se)
    # ci2 = stats.t.interval(confidence=0.95, df=df, loc=meanDiff2, scale=denom2)

    # tTest = stats.ttest_ind(groupDataA,groupDataB, equal_var=True,alternative="less")

def independentSampleTest(groupDataA, groupDataB, BgreaterThanA=True, prec=4, length=12, printText=False):
    if BgreaterThanA:
        oneSidedStr = "greater"
    else:
        oneSidedStr = "less"
    groupDescA = groupDataA.describe()
    groupDescB = groupDataB.describe()
    n1 = groupDescA["count"]
    n2 = groupDescB["count"]
    v1 = np.var(groupDataA, axis=0, ddof=1)
    v2 = np.var(groupDataB, axis=0, ddof=1)
    meanDiff = groupDescA["mean"]-groupDescB["mean"]
    prec = str(prec)




    line3 = "| Equal Var. |"
    line4 = "| Diff. Var. |"
    line0 = "|" + " |".rjust(len(line3)-1)
    line1 = "|" + " |".rjust(len(line3)-1)
    line2 = "|" + " |".rjust(len(line3)-1)

    # Levene's test
    LeveneTest = stats.levene(groupDataA,groupDataB, center='mean')
    line0 += "Levene's Test".center(2*length-1) + "|"
    line1 += "|".rjust(length) + "|".rjust(length)
    line2 += "F |".rjust(length) + "Signif. |".rjust(length)
    line3 += (("%0." + prec + "f |") % LeveneTest.statistic).rjust(length)
    if LeveneTest.pvalue < 0.001:
        line3 += "< 0.001 |".rjust(length)
    else:
        line3 += (("%0." + prec + "f |") % LeveneTest.pvalue).rjust(length)
    line4 += "|".rjust(length) + "|".rjust(length)

    # print("\nPerforming Independent Samples Test.")
    #
    # print("    Levene's test for equality of variances:")
    # print("        F = ",LeveneTest.statistic)
    # if LeveneTest.pvalue < 0.001:
    #     print("        Significance < 0.001 ")
    # else:
    #     print("        Significance = ",LeveneTest.pvalue)

    # First row
    line0 += "t-test for equality of means".center(8*length-1) + "|"
    tTest = stats.ttest_ind(groupDataA,groupDataB, equal_var=True, alternative=oneSidedStr)
    line1 += "|".rjust(length) + "|".rjust(length)
    line2 += "t |".rjust(length) + "d.f. |".rjust(length)
    line3 += (("%0." + prec + "f |") % tTest.statistic).rjust(length)
    df = n1 + n2 - 2.0
    svar = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
    denom = np.sqrt(svar * (1.0 / n1 + 1.0 / n2))
    line3 += (("%0." + prec + "f |") % df).rjust(length)
    line1 += "Significance".center(2*length-1) + "|"
    line2 += "p (1s) |".rjust(length) + "p (2s) |".rjust(length)
    if tTest.pvalue < 0.001:
        line3 += "< 0.001 |".rjust(length)
    else:
        line3 += (("%0." + prec + "f |") % tTest.pvalue).rjust(length)
    tTest = stats.ttest_ind(groupDataA,groupDataB, equal_var=True)
    if tTest.pvalue < 0.001:
        line3 += "< 0.001 |".rjust(length)
    else:
        line3 += (("%0." + prec + "f |") % tTest.pvalue).rjust(length)
    line1 += "Mean |".rjust(length) + "Std.Er. |".rjust(length)
    line2 += "Diff. |".rjust(length) + "Diff. |".rjust(length)
    line3 += (("%0." + prec + "f |") % meanDiff).rjust(length)
    line3 += (("%0." + prec + "f |") % denom).rjust(length)
    confInterval = stats.t.interval(confidence=0.95, df=df, loc=meanDiff, scale=denom)
    line1 += "95% Conf. Interval".center(2*length-1) + "|"
    line2 += "Lower |".rjust(length) + "Upper |".rjust(length)
    line3 += (("%0." + prec + "f |") % confInterval[0]).rjust(length)
    line3 += (("%0." + prec + "f |") % confInterval[1]).rjust(length)

    # Second Row
    tTest = stats.ttest_ind(groupDataA,groupDataB, equal_var=False, alternative=oneSidedStr)
    line4 += (("%0." + prec + "f |") % tTest.statistic).rjust(length)
    vn1 = v1 / n1
    vn2 = v2 / n2
    with np.errstate(divide='ignore', invalid='ignore'):
        df = (vn1 + vn2)**2 / (vn1**2 / (n1 - 1) + vn2**2 / (n2 - 1))
    df = np.where(np.isnan(df), 1, df)
    denom = np.sqrt(vn1 + vn2)
    line4 += (("%0." + prec + "f |") % df).rjust(length)
    line4 += (("%0." + prec + "f |") % tTest.pvalue).rjust(length)
    tTest = stats.ttest_ind(groupDataA,groupDataB, equal_var=False)
    line4 += (("%0." + prec + "f |") % tTest.pvalue).rjust(length)
    line4 += (("%0." + prec + "f |") % meanDiff).rjust(length)
    line4 += (("%0." + prec + "f |") % denom).rjust(length)
    confInterval = stats.t.interval(confidence=0.95, df=df, loc=meanDiff, scale=denom)
    line4 += (("%0." + prec + "f |") % confInterval[0]).rjust(length)
    line4 += (("%0." + prec + "f |") % confInterval[1]).rjust(length)

    textVariable = ""
    textVariable += "\n" + " "*4 + '-'*len(line3)
    textVariable += "\n" + " "*4 + line0
    textVariable += "\n" + " "*4 + line1
    textVariable += "\n" + " "*4 + line2
    textVariable += "\n" + " "*4 + '-'*len(line3)
    textVariable += "\n" + " "*4 + line3
    textVariable += "\n" + " "*4 + line4
    textVariable += "\n" + " "*4 + '-'*len(line3)

    if printText:
        print(textVariable)

    return textVariable

# From https://stackoverflow.com/questions/60784082/sum-of-square-within-and-between-group-anova-python
def avg(group): #Average List
    return float(sum(group))/len(group)
def sum_of_squares(group):
    mean = avg(group)
    return sum([(i-mean)**2 for i in group])